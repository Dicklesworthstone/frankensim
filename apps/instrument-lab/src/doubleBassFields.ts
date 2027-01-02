import * as T from "three";
import {Vector3 as V} from "three";
import {fieldMap,modalSkin} from "./celloRadiation";
import {flex} from "./violinBridge";
import type {Stage} from "./doubleBassStage";
import type {Frame,Take} from "./doubleBassRecital";
import type {Probes} from "./doubleBassProbes";
import {overlay} from "./doubleBassOverlay";

export type Settings={
  view:string; solo:number; vectors:boolean; wire:boolean; bending:boolean;
  relief:boolean; holes:boolean; phase:boolean; chosen:number;
  lane:number; marks:boolean; axes:boolean; loads:boolean; distance:number;
};

const modeWindow=.024;
const id=(key:string)=>document.getElementById(key)!;
const clamp=T.MathUtils.clamp;
function legend(start:string,end:string,colors:string){
  const where=id("legend");
  where.hidden=false;
  where.dataset.scale=colors;
  where.firstElementChild!.textContent=start;
  where.lastElementChild!.textContent=end;
}

function plates(stage:Stage){
  const {table,rear}=stage.model;
  const skins=[table,rear].map(modalSkin);
  const speed=new Float32Array(table.n+rear.n);
  const show=(on:boolean)=>{
    stage.model.insideBack.visible=!on;
    skins.forEach(s=>s.visible(on));
  };
  let last:Float32Array|undefined,previous=-1;
  return {show,draw(t:Take,s:Settings,frame:Frame,bank:Probes,moving:boolean,rms:boolean){
    const cfg=t.fields!,n=cfg.hz.length;
    const basis=bank.read(t,"plates",0),v=bank.page(t,frame,"motion",moving);
    if(!basis||!v)return false;
    if(basis.length!==speed.length*n||skins.some((a,i)=>a.n!==cfg.plates[i]))
      throw Error("The plate field belongs to a different body");
    const length=Math.round(modeWindow*cfg.plateRate);
    const end=length+Math.floor(frame.step*cfg.plateRate/96000);
    // Cache the dot products across camera moves and a paused frame.
    const key=(s.solo+1)+33*Number(rms)+66*end;
    if(last!==v||previous!==key){
      last=v;
      previous=key;
      for(let node=0;node<speed.length;node++){
        let sum=0;
        for(let j=rms?end-length+1:end;j<=end;j++){
          let u=0;
          if(s.solo>=0)u=basis[node*n+s.solo]!*v[j*n+s.solo]!;
          else{
            const b=node*n,x=j*n;
            for(let k=0;k<n;k++)u+=basis[b+k]!*v[x+k]!;
          }
          // Superpose before squaring. Two motions with opposite
          // phases can leave a patch almost at rest.
          sum+=rms?u*u:u;
        }
        speed[node]=rms?Math.sqrt(sum/length):sum;
      }
    }
    let peak=0;
    for(let i=0;i<speed.length;i++)peak=Math.max(peak,Math.abs(speed[i]!));
    const limit=Math.max(peak,1e-9);
    let offset=0;
    for(const skin of skins){
      skin.show(speed,offset,limit,rms,s.vectors);offset+=skin.n;
    }
    legend(rms?"0":"Inward",(rms?"RMS ":"Outward ")+(peak*1000).toPrecision(3)+" mm/s",rms?"rms":"signed");
    return true;
  }};
}

// Far-zone rays leave the one-metre reference plane with different
// phases. Retard each pressure trace and retain the 1/r spreading.
// Interpolate in angle before measuring a local mean square.
function radiation(stage:Stage,redraw:()=>void){
  const rays=120,rings=180,width=rays+1,n=(rings+1)*width;
  const grid=new T.BufferGeometry();
  const xyz=new T.BufferAttribute(new Float32Array(n*3),3).setUsage(T.DynamicDrawUsage);
  const coords=new T.BufferAttribute(new Float32Array(n*2),2).setUsage(T.DynamicDrawUsage);
  const faces:number[]=[],edges:number[]=[];
  const distance=new Float32Array(rings+1);
  const p=new Float32Array(n);
  for(let j=0;j<=rings;j++)for(let i=0;i<=rays;i++){
    const a=(i/rays-.5)*Math.PI,r=1+3*j/rings,k=j*width+i;
    distance[j]=r;
    xyz.setXYZ(k,r*Math.sin(a),0,r*Math.cos(a));
    if(i&&j)faces.push(k,k-1,k-width,k-width,k-1,k-1-width);
    if(i&&j%60===0)edges.push(k-1,k);
    if(j&&i%10===0)edges.push(k-width,k);
  }
  grid.setAttribute("position",xyz);grid.setAttribute("uv",coords);grid.setIndex(faces);
  const signed=fieldMap(false),rmsPalette=fieldMap(true);
  const material=new T.MeshBasicMaterial({map:signed,side:T.DoubleSide,toneMapped:false,
    polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:2});
  const mesh=new T.Mesh(grid,material);
  mesh.name="Direct pressure, 1 to 4 m";
  mesh.frustumCulled=false;stage.root.add(mesh);
  const cage=new T.BufferGeometry();
  cage.setIndex(edges);cage.setAttribute("position",xyz);
  const lines=new T.LineSegments(cage,new T.LineBasicMaterial({color:0xe1fffa,opacity:.23,transparent:true,depthWrite:false}));
  lines.frustumCulled=false;mesh.add(lines);
  const pick=new T.Mesh(new T.SphereGeometry(.047,16,12),new T.MeshBasicMaterial({color:0xffebae,toneMapped:false}));
  mesh.add(pick);
  let state:Settings|undefined,down:[number,number]|undefined;
  const canvas=id("stage");
  canvas.addEventListener("pointerdown",e=>{down=[e.clientX,e.clientY];});
  canvas.addEventListener("pointerup",e=>{
    if(!mesh.visible||!state||!down||Math.hypot(down[0]-e.clientX,down[1]-e.clientY)>4)return;
    const box=canvas.getBoundingClientRect();
    const ray=new T.Raycaster();
    ray.setFromCamera(new T.Vector2(2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height),stage.camera);
    const hit=ray.intersectObject(mesh,false)[0];
    if(!hit)return;
    const {x,z}=mesh.worldToLocal(hit.point);
    state.distance=clamp(Math.round(10*Math.hypot(x,z))/10,1,4);
    if(!state.holes){
      state.chosen=clamp(Math.round(Math.atan2(x,z)*12/Math.PI)+6,0,12);
      const menu=document.querySelector<HTMLSelectElement>("[aria-label=Azimuth]");
      if(menu)menu.value=String(state.chosen);
    }
    redraw();
  });
  return {mesh,draw(t:Take,s:Settings,frame:Frame,bank:Probes,moving:boolean,rms:boolean){
    const m=t.fields!,samples=bank.page(t,frame,"air",moving);
    if(!samples)return;
    state=s;
    const [x,y,z]=m.origin;
    mesh.position.set(x,z,-y);
    const rate=m.airRate,now=.04*rate+frame.step*rate/96000;
    const count=rms?Math.round(rate*.001):1;
    const cols=m.angles.length+1;
    let peak=0;
    for(let j=0;j<=rings;j++){
      const r=distance[j]!,index=now-(r-1)*rate/m.c;
      const t0=Math.floor(index),frac=index-t0;
      for(let i=0;i<=rays;i++){
        const a=i*(cols-2)/rays,lo=s.holes?cols-1:Math.floor(a);
        const theta=s.holes||lo===cols-2?0:a-lo;
        let sum=0;
        for(let n=0;n<count;n++){
          const u=(t0-n)*cols+lo;
          let pressure=samples[u]!*(1-frac)+samples[u+cols]!*frac;
          if(theta)pressure+=(samples[u+1]!*(1-frac)+samples[u+cols+1]!*frac-pressure)*theta;
          sum+=rms?pressure*pressure:pressure;
        }
        const value=(rms?Math.sqrt(sum/count):sum)/r;
        p[j*width+i]=value;
        peak=Math.max(peak,Math.abs(value));
      }
    }
    const limit=Math.max(peak,.0001);
    for(let i=0;i<n;i++){
      const relative=p[i]!/limit;
      coords.setXY(i,rms?relative:.5+.5*relative,.5);
      xyz.setY(i,s.relief?.31*relative:0);
    }
    const j=s.holes?6:s.chosen;
    const k=Math.round((s.distance-1)*60)*width+j*10;
    pick.position.fromBufferAttribute(xyz,k);
    xyz.needsUpdate=coords.needsUpdate=true;
    material.map=rms?rmsPalette:signed;
    legend(rms?"0":"Rarefaction",(rms?"1 ms RMS ":"Compression ")+(peak*1000).toPrecision(3)+" mPa",rms?"rms":"signed");
    return {p:pick.position.clone().add(mesh.position),distance:s.distance,holes:s.holes,azimuth:m.angles[j]!,level:p[k]!};
  }};
}

function bridge(stage:Stage,redraw:()=>void){
  const beam=stage.model.bridge;
  const strain=flex(beam.vertices,beam.faces);
  const parent=stage.model.carving.parent!;
  parent.add(strain.mesh);
  const canvas=id("stage");
  let down:[number,number]|undefined;
  canvas.addEventListener("pointerdown",e=>{down=[e.clientX,e.clientY];});
  canvas.addEventListener("pointerup",e=>{
    if(!down||!strain.mesh.visible||Math.hypot(down[0]-e.clientX,down[1]-e.clientY)>4)return;
    const box=canvas.getBoundingClientRect();
    strain.pick(stage.camera,2*(e.clientX-box.left)/box.width-1,1-2*(e.clientY-box.top)/box.height);
    redraw();
  });
  const show=(on:boolean)=>{
    stage.model.carving.visible=!on;
    stage.model.revealBridge(on);
    strain.mesh.visible=on;
  };
  return {show,directions:strain.directions,draw(t:Take,s:Settings,frame:Frame,bank:Probes,moving:boolean){
    const cfg=t.fields!;
    const map=bank.read(t,"bridge",0),q=bank.page(t,frame,"flex",moving);
    if(!map||!q)return false;
    const at=Math.floor(frame.step*cfg.flexRate/96000)*cfg.modes;
    const probe=strain.deform(map,cfg.modes,k=>q[at+k]!,s.bending?450:1,s.wire);
    const kind=probe.locked?"Cell "+(probe.id+1):"Peak";
    const value=(probe.value>0?"+":"")+probe.value.toFixed(2);
    legend("− µε",kind+" "+value+" µε","strain");
    return true;
  }};
}

export function fields(stage:Stage,redraw:()=>void){
  const annotate=overlay(stage);
  let platesView:ReturnType<typeof plates>|undefined,waves:ReturnType<typeof radiation>|undefined;
  let cut:ReturnType<typeof bridge>|undefined;
  return (t:Take,s:Settings,f:Frame,bank:Probes,moving:boolean,rms:boolean)=>{
    let showModes=false,showBridge=false,point:ReturnType<ReturnType<typeof radiation>["draw"]>;
    id("legend").hidden=true;
    if(t.fields){
      if(s.view==="modes")showModes=(platesView??=plates(stage)).draw(t,s,f,bank,moving,rms);
      if(s.view==="air")point=(waves??=radiation(stage,redraw)).draw(t,s,f,bank,moving,rms);
      if(s.view==="bridge"&&stage.lens==="bridge"&&s.phase)
        showBridge=(cut??=bridge(stage,redraw)).draw(t,s,f,bank,moving);
    }
    platesView?.show(showModes);
    cut?.show(showBridge);
    if(waves)waves.mesh.visible=!!point;
    annotate(t,{...s,point,directions:showBridge?cut?.directions:undefined});
  };
}
