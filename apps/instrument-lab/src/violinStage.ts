import * as T from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {plate, varnish, bowModel} from "./luthier";
import table from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h6.tsv?raw";
import neck from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/neck-sections.tsv?raw";
import fingerboard from "../../../data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/fingerboard-sections.tsv?raw";

export type Meta={nut:number[][];bridge:number[][];station:number[];radii:number[];hair:number;
  samples:number;rate:number;vertices:number;bars:number[];hz:number[];slipPeak:number;audio:string};
export type Field={meta:Meta;shape:Float32Array;frames:Float32Array;slip:Int8Array};
type Part={name:string;vertices:T.Vector3[];normals:T.Vector3[];faces:number[];thickness:number};
const V=T.Vector3;
const vec=(p:number[])=>new V(p[0],p[2],-p[1]!);
const positions=(values:number[])=>new T.Float32BufferAttribute(values,3);

function scan(){
  const parts:Part[]=[];
  for(const line of table.split("\n")){
    const r=line.split("\t");
    if(r[0]==="component") parts.push({name:r[1]!,vertices:[],normals:[],faces:[],thickness:Number(r[3])});
    const p=parts.at(-1)!;
    if(r[0]==="node"){
      p.vertices.push(vec(r.slice(1,4).map(Number)));
      p.normals.push(vec(r.slice(4,7).map(Number)).normalize());
    }
    if(r[0]==="tri") p.faces.push(...r.slice(1,4).map(Number));
  }
  return parts;
}

function object(parent:T.Object3D,geo:T.BufferGeometry,material:T.Material){
  const mesh=new T.Mesh(geo,material);
  mesh.castShadow=mesh.receiveShadow=true;
  parent.add(mesh);
  return mesh;
}
function rod(parent:T.Object3D,a:T.Vector3,b:T.Vector3,r:number,m:T.Material,r2=r){
  const piece=object(parent,new T.CylinderGeometry(r2,r,a.distanceTo(b),20),m);
  piece.position.copy(a).lerp(b,.5);
  piece.quaternion.setFromUnitVectors(new V(0,1,0),b.clone().sub(a).normalize());
  return piece;
}
function solid(p:Part){
  const v=p.vertices.map(a=>a.clone()), ix=p.faces.slice();
  if(p.name==="bridge" || p.name==="bass-bar"){
    const n=v.length, borders=new Map<string,[number,number]>();
    p.vertices.forEach((point,i)=>{
      const normal=p.name==="bridge"?new V(0,1,0):p.normals[i]!;
      v[i]!.addScaledVector(normal,p.thickness/2);
      v.push(point.clone().addScaledVector(normal,-p.thickness/2));
    });
    for(let j=0;j<p.faces.length;j+=3){
      const tri=p.faces.slice(j,j+3);
      ix.push(...tri.map(i=>i+n).reverse());
      tri.forEach((a,k)=>{
        const b=tri[(k+1)%3]!, id=[Math.min(a,b),Math.max(a,b)].join("/");
        if(!borders.delete(id)) borders.set(id,[a,b]);
      });
    }
    for(const [a,b] of borders.values())ix.push(a,b,b+n,a,b+n,a+n);
  }
  const g=new T.BufferGeometry().setFromPoints(v);
  g.setIndex(ix);
  g.setAttribute("uv",new T.Float32BufferAttribute(v.flatMap(a=>[.5+a.z*5+a.x*3,.62+a.y*2]),2));
  g.computeVertexNormals();
  return g;
}

// Loft the measured section bounds. Cross-section profiles, peg hardware
// and tailpiece contours are illustrative where the shell ends.
function loft(rows:number[][],board=false){
  const pts:T.Vector3[]=[],ix:number[]=[],uv:number[]=[];
  const steps=40;
  rows.forEach((r,j)=>{
    const [y,x,w,low,high]=r as [number,number,number,number,number];
    for(let i=0;i<steps;i++){
      const u=2*Math.PI*i/steps, a=Math.cos(u), b=Math.sin(u);
      const z=board ? high-(high-low)*(.65*a*a+.35*(1-Math.sign(b)*Math.sqrt(Math.abs(b)))/2)
        : low+(high-low)*(.5+b/2);
      pts.push(new V(x+w*a,y,z).multiplyScalar(.001));
      uv.push(.5+(x+w*a)/260,.12+y/450);
      if(j){
        const k=j*steps+i, next=j*steps+(i+1)%steps;
        ix.push(k-steps,k,next,next,next-steps,k-steps);
      }
    }
  });
  for(const k of [0,pts.length-steps])for(let i=1;i<steps-1;i++)ix.push(k,k+i,k+i+1);
  const g=new T.BufferGeometry().setFromPoints(pts);
  g.setAttribute("uv",new T.Float32BufferAttribute(uv,2));
  g.setIndex(ix);g.computeVertexNormals();return g;
}
function sections(data:string){
  return data.trim().split("\n").slice(2).map(line=>{
    const r=line.split("\t").map(Number);
    return [r[0]!, (r[4]!+r[5]!)/2,(r[5]!-r[4]!)/2,-r[7]!,-r[6]!];
  });
}

function violin(m:Meta){
  const group=new T.Group(),front=new T.Group(),back=new T.Group(), fittings=new T.Group();
  const map=new T.Group(), stick=new T.Group(), wires=new T.Group();
  group.add(front,back,fittings,map,wires,stick);
  const parts=scan(),spruce=varnish(),maple=varnish(true);
  // Use the luthier's bevels at violin scale. The input and output
  // midsurface coordinates coincide after this uniform unit conversion.
  const enlarged=parts.map(p=>({...p,vertices:p.vertices.map(v=>v.clone().multiplyScalar(2))}));
  front.scale.setScalar(.5);back.scale.setScalar(.5);
  plate(front,enlarged,true,spruce);
  const inside=plate(back,enlarged,false,maple);
  const lining=new T.MeshStandardMaterial({color:0x110906,roughness:.88,side:T.DoubleSide});
  const wall=object(back,inside.piece.geometry,lining);
  wall.position.z=.003;
  const ebony=new T.MeshPhysicalMaterial({color:0x100e0e,roughness:.45,clearcoat:.16,side:T.DoubleSide});
  const silver=new T.MeshStandardMaterial({color:0xd4c5ad,metalness:.52,roughness:.28});
  const gold=new T.MeshStandardMaterial({color:0xf7b658,metalness:.45,roughness:.33});
  const pale=new T.MeshStandardMaterial({color:0xf1cb8b,roughness:.49,side:T.DoubleSide});
  const panels:T.Vector3[]=[],indices:number[]=[];
  for(const p of parts){
    if(p.name.startsWith("top-") || p.name.startsWith("back-")){
      const start=panels.length;
      panels.push(...p.vertices);
      indices.push(...p.faces.map(i=>i+start));
    }else object(group,solid(p),p.name==="rib"?maple:pale);
  }
  if(panels.length!==m.vertices)throw Error("Plate probe order does not match the violin");
  const skin=new T.BufferGeometry().setFromPoints(panels);
  skin.setIndex(indices);
  const colors=new T.BufferAttribute(new Float32Array(3*panels.length),3);
  skin.setAttribute("color",colors);
  object(map,skin,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
  object(group,loft(sections(neck)),maple);
  // The pegbox and scroll are outside the vibrating mesh. Follow the
  // last scanned section widths with a pair of carved volutes.
  const ridge=new T.MeshPhysicalMaterial({color:0x8b3513,clearcoat:.48,roughness:.36});
  for(const sign of [-1,1]){
    const spiral=Array.from({length:130},(_,j)=>{
      const t=j/129, a=4*Math.PI*t, radius=.018-.016*t;
      return new V(.0054+sign*(.011+.011*t),.300-radius*Math.cos(a),-.030+radius*Math.sin(a));
    });
    object(group,new T.TubeGeometry(new T.CatmullRomCurve3(spiral),128,.0025,12,false),ridge);
    rod(group,new V(.0054,.3,-.03),new V(.0054+sign*.024,.3,-.03),.012,ridge,.0045);
  }
  object(fittings,loft(sections(fingerboard),true),ebony);
  object(fittings,loft([[-266,0,5,5,10],[-238,0,8,12,20],[-215,0,10,17,25],
    [-188,0,15,24,31],[-172,0,19,28,36],[-161,0,19,29,37]]),ebony);
  rod(fittings,new V(-.018,-.166,.036),new V(.018,-.166,.036),.0008,gold);
  const nuts=m.nut.map(vec),bridge=m.bridge.map(vec);
  const contact=bridge.map((pt,i)=>pt.clone().lerp(nuts[i]!,m.station[i]!/pt.distanceTo(nuts[i]!)));
  const arc=[0];
  for(let i=1;i<4;i++)arc.push(arc[i-1]!+Math.hypot(contact[i]!.x-contact[i-1]!.x,contact[i]!.z-contact[i-1]!.z));
  rod(group,nuts[0]!.clone().add(new V(-.004,0,0)),nuts[3]!.clone().add(new V(.004,0,0)),.002,ebony);
  const strings=bridge.map((b,i)=>{
    const y=.227+i*.014, dir=i%2?-1:1, z=-.009-i*.006;
    const shaft=new V(.005+dir*.029,y,z), ferrule=new V(.005+dir*.022,y,z);
    rod(group,new V(.005-dir*.016,y,z),shaft,.0029,ebony);
    rod(group,ferrule,shaft,.0038,gold);
    const peg=object(group,new T.SphereGeometry(.009,24,14),ebony);
    peg.position.copy(shaft);peg.position.x+=dir*.004;peg.scale.set(.94,1,.44);
    rod(fittings,nuts[i]!,new V(.005,y,z),.00031,silver);
    const tail=new V((i-1.5)*.0095,-.161,.036);
    rod(fittings,tail,b,m.radii[i]!,silver);
    rod(fittings,tail,b.clone().lerp(tail,.68),.00066,new T.MeshStandardMaterial({color:[0x992713,0x472e94,0x294096,0xa27b2a][i]!}));
    const pin=object(fittings,new T.SphereGeometry(.0016),gold);pin.position.copy(tail);
    return rod(wires,b,nuts[i]!,m.radii[i]!,silver);
  });
  const markers=bridge.map(()=>object(wires,new T.SphereGeometry(.0022,16,12),
    new T.MeshBasicMaterial({color:0xffca76})));
  const touches=contact.map(pt=>{
    const dot=object(wires,new T.SphereGeometry(.002,20,12),new T.MeshBasicMaterial({color:0x77ecdc}));
    dot.position.copy(pt);return dot;
  });
  const flow=bridge.map(pt=>{
    const arrow=new T.Group();
    const material=new T.MeshBasicMaterial();
    const shaft=object(arrow,new T.CylinderGeometry(.001,.001,1,12),material);
    const head=object(arrow,new T.ConeGeometry(.0036,.007,18),material);
    arrow.position.copy(pt);
    arrow.position.y-=.008;
    group.add(arrow);
    return {arrow,shaft,head,material};
  });
  bowModel(stick,m.hair,ebony,silver);
  const teal=new T.Color(0x2edbc3),amber=new T.Color(0xff8234),zero=new T.Color(0x102332);
  const tint=new T.Color();
  function pose(field:Field,r:Float32Array,view:number,mode:number){
    const cut=view===3, heat=view===2;
    lining.color.setHex(cut?0x885138:0x100806);
    front.visible=!cut&&!heat;back.visible=!heat;map.visible=heat;fittings.visible=!cut;
    stick.visible=!cut&&!heat;
    const weights=r.subarray(6,10);
    let load=0, center=0;
    weights.forEach((value,i)=>{load+=value;center+=i*value});
    const index=load>0?center/load:1.5;
    const lo=Math.min(2,Math.floor(index)), frac=index-lo;
    const pt=contact[lo]!.clone().lerp(contact[lo+1]!,frac);
    // The hair coordinate increases from the frog towards the tip (-X).
    const tangent=(i:number)=>contact[Math.min(3,i+1)]!.clone().sub(contact[Math.max(0,i-1)]!).normalize();
    const axis=tangent(lo).lerp(tangent(lo+1),frac).normalize();
    stick.quaternion.setFromUnitVectors(new V(1,0,0),axis);
    const offset=arc[3]!/2-T.MathUtils.lerp(arc[lo]!,arc[lo+1]!,frac);
    stick.position.copy(pt).addScaledVector(axis,r[0]!+offset);
    if(!load)stick.position.z+=.005;
    for(let i=0;i<4;i++){
      // Signed mean work per second, not instantaneous force vectors.
      // Positive power points into the body. Length saturates at 40 mm.
      const {arrow,shaft,head,material}=flow[i]!;
      const power=r[10+i]!,span=.04*Math.tanh(Math.abs(power)/.002);
      arrow.visible=cut && span>0;
      arrow.rotation.x=power>0?-Math.PI/2:Math.PI/2;
      shaft.scale.y=span;shaft.position.y=span/2;
      const tip=Math.min(1,span/.007);
      head.scale.setScalar(tip);head.position.y=span+.0035*tip;
      material.color.copy(power>0?teal:amber);
      const dot=touches[i]!,marker=markers[i]!;
      dot.visible=view===1 && weights[i]!>0;
      dot.scale.setScalar(Math.sqrt(weights[i]!));
      marker.visible=view===1 && r[i+2]!<.9999;
      marker.position.copy(bridge[i]!).lerp(nuts[i]!,r[i+2]!);
      strings[i]!.scale.set(field.meta.radii[i]!/m.radii[i]!,1,field.meta.radii[i]!/m.radii[i]!);
    }
    if(heat){
      for(let i=0;i<panels.length;i++){
        let v=0;
        if(mode>=0)v=field.shape[i*12+mode]!*r[18+mode]!;
        else for(let k=0;k<12;k++)v+=field.shape[i*12+k]!*r[18+k]!;
        tint.copy(zero).lerp(v<0?teal:amber,Math.tanh(Math.abs(v)/.003));
        colors.setXYZ(i,tint.r,tint.g,tint.b);
      }
      colors.needsUpdate=true;
    }
  }
  return {group,pose};
}

type CanvasRenderer=Pick<T.WebGLRenderer,"setDrawingBufferSize"|"render"|"dispose"|"shadowMap">;
type GPU=CanvasRenderer & {init():Promise<void>;renderAsync(s:T.Scene,c:T.Camera):Promise<void>;onDeviceLost:()=>void};
type RendererAPI={createWebGPURendererClass(t:typeof import("three/webgpu"),opt:object):new(opt:object)=>GPU};
const [load]=Object.values(import.meta.glob<RendererAPI>("../../../../franken_threed/tools/ingest/three_renderer.mjs"));

export async function start(canvas:HTMLCanvasElement,meta:Meta,status:HTMLElement){
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(32,1,.002,12);
  const {group,pose}=violin(meta);scene.add(group);
  const sky=new T.HemisphereLight(0xfff7ed,0xffc39e,.78);scene.add(sky);
  for(const [x,y,z,color,power] of [[-.6,.55,.65,0xffe6c4,3.1],[.6,.1,.35,0xd2ebff,1.35],[0,.4,-.6,0xffce8e,3.2]] as const){
    const light=new T.DirectionalLight(color,power);light.position.set(x,y,z);
    if(x<0){
      light.castShadow=true;
      Object.assign(light.shadow.camera,{left:-.43,right:.43,top:.43,bottom:-.43,near:.01,far:2});
      light.shadow.mapSize.set(2048,2048);light.shadow.bias=-.00008;
    }
    scene.add(light);
  }
  const controls=new OrbitControls(camera,canvas);
  controls.minDistance=.06;controls.maxDistance=2.3;
  controls.zoomToCursor=true;
  const gpu=(navigator as Navigator & {gpu?:{requestAdapter():Promise<unknown>}}).gpu;
  let renderer:CanvasRenderer, cinematic:GPU|undefined;
  const adapter=await gpu?.requestAdapter().catch(()=>null);
  if(adapter && load){
    const [api,web]=await Promise.all([load(),import("three/webgpu")]);
    const Cinema=api.createWebGPURendererClass(web,{visualPreset:"cinematic",visualStaging:"none",
      autoIbl:"none",agxLook:"punchy",idleRefine:true,idleMaxSamples:16,maxDraws:384,
      firstAdapter:{gpu,adapter},dof:false});
    const device=new Cinema({canvas,alpha:true,antialias:true});
    await device.init();
    device.onDeviceLost=()=>{status.textContent="Graphics device lost. Reload to restore 3D."};
    renderer=cinematic=device;
    status.textContent="Preparing WebGPU scene…";
  }else{
    const fallback=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    fallback.toneMapping=T.ACESFilmicToneMapping;
    fallback.outputColorSpace=T.SRGBColorSpace;renderer=fallback;
    status.textContent="WebGL fallback · WebGPU unavailable";
  }
  renderer.shadowMap.enabled=true;
  let busy=false,queued=false,current=0;
  async function draw(){
    if(busy){queued=true;return}
    busy=true;
    try{
      if(cinematic)await cinematic.renderAsync(scene,camera);
      else renderer.render(scene,camera);
      if(cinematic)status.textContent="FrankenThreeD · WebGPU";
      canvas.dataset.ready="yes";
    }catch(e){status.textContent="3D render failed. Reload to retry.";console.error(e)}
    finally{busy=false;if(queued){queued=false;void draw()}}
  }
  function reset(view=current){
    current=view;
    const close=view===1, portrait=view===0, narrow=camera.aspect<1;
    group.rotation.z=portrait?(narrow?-.38:-1.1):close?-.15:-.49;
    controls.target.set(0,portrait?-.021:close?-.08:-.09,close?.046:.013).applyEuler(group.rotation);
    const size=portrait?(narrow?.71:Math.max(.46,.74/camera.aspect)):close?.16:.425;
    const direction=close?new V(.43,-.96,.62):view===3?new V(.61,-.69,.68):new V(-.24,-.32,1);
    camera.position.copy(controls.target).addScaledVector(direction.normalize(),size/.574);
    controls.update();void draw();
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h)return;
    renderer.setDrawingBufferSize(w,h,Math.max(1.5,window.devicePixelRatio));
    camera.aspect=w/h;camera.updateProjectionMatrix();reset();
  }
  controls.addEventListener("change",draw);
  const observer=new ResizeObserver(resize);observer.observe(canvas);resize();
  return {reset,show(field:Field,r:Float32Array,view:number,mode=-1){
    pose(field,r,view,mode);
    if(current!==view)reset(view);else void draw();
  }};
}
