import * as T from "three";
import {barEnd,type Cycle,type Field,type Meta} from "./violinReplay.ts";

// Diagram in the transverse plane. The ring scale is independent of the
// central specimen, which is enlarged to keep the violin legible.
export function wavefront(){
  const steps=156,rays=48,count=(steps+1)*rays;
  const geometry=new T.BufferGeometry();
  const xyz=new T.BufferAttribute(new Float32Array(3*count),3);
  const colour=new T.BufferAttribute(new Float32Array(3*count),3);
  const cells:number[]=[];
  for(let i=0;i<=steps;i++)for(let j=0;j<rays;j++){
    const radius=.125*(1+2.6*i/steps);
    const a=2*Math.PI*j/rays,k=i*rays+j,next=i*rays+(j+1)%rays;
    xyz.setXYZ(k,radius*Math.sin(a),0,radius*Math.cos(a));
    if(i>0)cells.push(k-rays,k,next,next,next-rays,k-rays);
  }
  geometry.setIndex(cells);geometry.setAttribute("position",xyz);geometry.setAttribute("color",colour);
  const mesh=new T.Mesh(geometry,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false}));
  mesh.frustumCulled=false;mesh.visible=false;
  mesh.position.set(0,-.106,.021);
  const contour=new T.Color("#fff1ce");
  const tint=new T.Color(),blue=new T.Color("#47ddd9"),red=new T.Color("#ff9964"),black=new T.Color("#0d1c34");
  function update(cycle:Cycle,n:number){
    for(let i=0;i<=steps;i++)for(let j=0;j<rays;j++){
      const p=cycle.pressure(n,j,1+2.6*i/steps);
      const v=Math.tanh(p/.23),k=i*rays+j;
      xyz.setY(k,-.042*v);
      tint.copy(black).lerp(v>=0?red:blue,Math.abs(v));
      // Paint distance contours on the displaced surface so a trough
      // cannot hide them below a stationary line at zero pressure.
      if(i===0||i===60||i===120||i===steps)tint.lerp(contour,.45);
      colour.setXYZ(k,tint.r,tint.g,tint.b);
    }
    xyz.needsUpdate=colour.needsUpdate=true;
  }
  return {mesh,update};
}

const colour=(t:number)=>new T.Color("#122438").lerp(new T.Color("#50dfca"),Math.min(1,t*1.6))
  .lerp(new T.Color("#ffac52"),Math.max(0,t*2.5-1.5));
const palette=Array.from({length:256},(_,i)=>colour(i/255));
const heat=palette.map(c=>c.getStyle());
const compress=(mw:number)=>Math.round(255*Math.sqrt(mw/(mw+.35)));
export const powerText=(mw:number)=>mw===0?"0 mW":mw<.001?
  (mw*1000).toPrecision(3)+" µW":mw.toFixed(3)+" mW";
const energy=(f:Field,i:number,k:number)=>1000*f.meta.watts[k]!*(f.levels[i*f.meta.modes+k]!/255)**4;

// The 128 solid-angle samples are precisely the points used in the
// resistance quadrature. Triangle interiors interpolate the display only.
export function rose(meta:Meta){
  const rays=meta.directions.map(([x,y,z])=>new T.Vector3(x,z,-y!));
  const points=new T.BufferAttribute(new Float32Array(3*rays.length),3);
  const inks=new T.BufferAttribute(new Float32Array(3*rays.length),3);
  const triangles=meta.hull.flatMap(([i,j,k])=>{
    const a=rays[i!]!,b=rays[j!]!,c=rays[k!]!;
    return a.clone().cross(b).dot(c)>0?[i!,j!,k!]:[i!,k!,j!];
  });
  const geometry=new T.BufferGeometry();
  geometry.setAttribute("position",points);geometry.setAttribute("color",inks);
  geometry.setIndex(triangles);
  const group=new T.Group();
  const surface=new T.Mesh(geometry,new T.MeshBasicMaterial({vertexColors:true,
    side:T.DoubleSide,transparent:true,opacity:.27,depthWrite:false}));
  surface.frustumCulled=false;
  const edges=new T.BufferGeometry();
  edges.setAttribute("position",points);edges.setAttribute("color",inks);
  edges.setIndex(triangles.flatMap((a,i)=>{
    const b=triangles[i%3===2?i-2:i+1]!;
    return a<b?[a,b]:[];
  }));
  const grid=new T.LineSegments(edges,new T.LineBasicMaterial({vertexColors:true,
    transparent:true,opacity:.66,depthWrite:false}));
  grid.frustumCulled=false;
  group.add(surface,grid);
  const dot=new T.Mesh(new T.SphereGeometry(.008,16,12),new T.MeshBasicMaterial({color:0xffedc3}));
  const stem=new T.Mesh(new T.CylinderGeometry(.0008,.0008,1,9),dot.material);
  const pole=new T.Vector3(0,1,0);
  group.add(dot,stem);
  let weights=new Float64Array(meta.modes);
  let sum=0,high=-1,focus=0;
  function update(f:Field,i:number,mode:number){
    sum=0;high=-1;
    const count=f.meta.modes;
    if(weights.length!==count)weights=new Float64Array(count);
    for(let k=0;k<count;k++){
      const w=mode<0||mode===k?energy(f,i,k):0;
      weights[k]=w;sum+=w;
    }
    for(const [j,p] of rays.entries()){
      let mw=0;
      if(mode>=0)mw=sum*f.directivity[j*count+mode]!;
      else for(let k=0;k<count;k++)mw+=weights[k]!*f.directivity[j*count+k]!;
      // A single mode's pattern is relative to that mode's own mean
      // power. Keep the absolute mW visible even when the mode is faint.
      const scale=mode<0?mw:sum>0?.24*mw/sum:0;
      const radius=.092+.31*Math.sqrt(scale/(scale+.55));
      const c=palette[compress(scale)]!;
      points.setXYZ(j,p.x*radius,p.y*radius,p.z*radius);
      inks.setXYZ(j,c.r,c.g,c.b);
      if(mw>high){high=mw;focus=j}
    }
    points.needsUpdate=inks.needsUpdate=true;
    dot.position.fromBufferAttribute(points,focus);
    stem.position.copy(dot.position).multiplyScalar(.5);
    stem.scale.y=dot.position.length();
    stem.quaternion.setFromUnitVectors(pole,rays[focus]!);
    group.visible=sum>0;
  }
  return {group,update,dot,reading:()=>({sum,high,focus})};
}

// Bar-sized strips from the actual 96 kHz velocity integrals. The rows
// are modes ordered by frequency. This is not an FFT of the recording.
export function resonances(){
  const plot=document.querySelector<HTMLCanvasElement>("#overtones")!;
  const ctx=plot.getContext("2d")!;
  const block=document.createElement("canvas");
  const pixels=block.getContext("2d")!;
  const info=document.getElementById("overtone")!;
  const {width,height}=plot;
  const left=107,span=width-left-10,top=10,h=height-21;
  let last:Field|undefined,first=-1,limit=-1;
  function update(f:Field,frame:number,bar:number,mode:number){
    const m=f.meta;
    const start=Math.floor(m.bars[bar-1]!/10),end=Math.ceil(barEnd(m,bar)/10);
    if(f!==last||first!==start||end!==limit){
      block.width=end-start;block.height=m.modes;
      for(let i=start;i<end;i++){
        for(let k=0;k<m.modes;k++){
          pixels.fillStyle=heat[compress(energy(f,i-f.first,k)*14)]!;
          pixels.fillRect(i-start,m.modes-1-k,1,1);
        }
      }
      last=f;first=start;limit=end;
    }
    ctx.clearRect(0,0,width,height);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(block,left,top,span,h);
    ctx.font="23px 'JetBrains Mono',monospace";
    ctx.textAlign="right";ctx.textBaseline="middle";
    const y=(k:number)=>top+h*(1-(k+.5)/m.modes);
    for(const k of [0,Math.floor(m.modes/2),m.modes-1]){
      ctx.fillStyle="#adc7cd";
      ctx.fillText(Math.round(m.frequencies[k]!)+" Hz",left-9,Math.max(16,Math.min(height-16,y(k))));
    }
    const x=left+span*(frame+f.first-start)/(end-start);
    ctx.fillStyle="#fafffc";ctx.fillRect(x,top,2,h);
    if(mode>=0)ctx.fillRect(left,y(mode),span,1);
    let strongest=0;
    for(let k=1;k<m.modes;k++)if(energy(f,frame,k)>energy(f,frame,strongest))strongest=k;
    const k=mode>=0?mode:strongest;
    info.textContent=(mode>=0?"Selected":"Strongest")+" · "+m.frequencies[k]!.toFixed(1)+" Hz · "+powerText(energy(f,frame,k));
  }
  function hit(e:MouseEvent){
    const rect=plot.getBoundingClientRect();
    const x=width*(e.clientX-rect.left)/rect.width;
    const y=height*(e.clientY-rect.top)/rect.height;
    if(!last||x<left||y<top||y>=top+h||x>=left+span)return;
    return {mode:last.meta.modes-1-Math.floor(last.meta.modes*(y-top)/h),
      time:.01*(first+(limit-first)*(x-left)/span)};
  }
  return {update,hit};
}
