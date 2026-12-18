import * as T from "three";
import { type Air, pressureGrid } from "./celloAcoustics";

// A radial slice of the front half-space at bridge height. Vertices are
// in metres, including the one-metre contour and the three microphones.
export function radiation(air:Air, origin:T.Vector3) {
  const root=new T.Group();
  root.position.copy(origin);
  const span=Math.PI*.41;
  const angles=Array.from({length:121},(_,i)=>(i-60)*span/60);
  // Include the receivers exactly, so a raised grid line and its
  // distance guide always use the same interpolated pressure.
  const channels=[23,60,97];
  channels.forEach((col,i)=>{angles[col]=(i-1)*Math.PI/4;});
  const radii=Array.from({length:121},(_,i)=>.12+i*.01);
  let sample=pressureGrid(air,radii,angles);
  const xyz:number[]=[], triangles:number[]=[];
  const point=(r:number,t:number)=>new T.Vector3(r*Math.sin(t),0,r*Math.cos(t));
  for (let j=0;j<radii.length;j++) for (let i=0;i<angles.length;i++) {
    const k=j*angles.length+i;
    xyz.push(...point(radii[j]!,angles[i]!).toArray());
    if (j && i) triangles.push(k,k-1,k-angles.length,k-angles.length,k-1,k-angles.length-1);
  }
  const g=new T.BufferGeometry();
  const positions=new T.Float32BufferAttribute(xyz,3).setUsage(T.DynamicDrawUsage);
  g.setAttribute("position",positions);
  const colors=new T.BufferAttribute(new Float32Array(xyz.length),3);
  colors.setUsage(T.DynamicDrawUsage);
  g.setAttribute("color",colors);
  g.setIndex(triangles);
  root.add(new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false})));
  const guides:{attribute:T.BufferAttribute;indices:number[]}[]=[];
  function guide(indices:number[],opacity:number) {
    const attribute=new T.BufferAttribute(new Float32Array(indices.length*3),3).setUsage(T.DynamicDrawUsage);
    guides.push({attribute,indices});
    const line=new T.Line(new T.BufferGeometry().setAttribute("position",attribute),new T.LineBasicMaterial({
      color:0xc1eeff, transparent:true, opacity, depthWrite:false,
    }));
    line.position.y=.002;
    root.add(line);
  }
  for(let j=0;j<radii.length;j+=1){
    const cm=12+j;
    if(cm%5===0 || j===0 || j===radii.length-1)
      guide(angles.map((_,i)=>j*angles.length+i),cm===100 ? .8 : cm%25===0 ? .31 : .105);
  }
  for(const col of channels)guide(radii.map((_,j)=>j*angles.length+col),.45);
  const mics=Array.from(document.querySelectorAll<HTMLElement>(".mics button")).map((button,i)=>{
    const t=(i-1)*Math.PI/4;
    // A fixed reference marker for the microphone in the sampling plane.
    return { button, at:point(1,t).add(origin) };
  });
  const key=document.querySelector(".map-key")!;
  const low=document.getElementById("scale-low")!, high=document.getElementById("scale-high")!;
  function ramp(hex:number[]) {
    const stops=hex.map(value=>new T.Color(value));
    return Array.from({length:513},(_,i)=>{
      const t=i/512*(stops.length-1), k=Math.min(stops.length-2,Math.floor(t));
      return stops[k]!.clone().lerp(stops[k+1]!,t-k);
    });
  }
  const signed=ramp([0xb0fcff,0x2798f8,0x2542b8,0x0b192a,0x9c3825,0xff8739,0xffef9e]);
  const power=ramp([0x0b192a,0x193880,0x167aad,0x2de3c7,0xffe18a]);
  let last=-1, lastRms=false, lastPair=false,lastRelief=false;
  return {
    root,
    replace(next:Air) {
      sample=pressureGrid(next,radii,angles);
      last=-1;
    },
    project(camera:T.Camera,canvas:HTMLCanvasElement) {
      for (const {button,at} of mics) {
        const pt=at.clone().project(camera);
        button.style.left=(canvas.offsetLeft+(1+pt.x)*canvas.clientWidth/2)+"px";
        button.style.top=(canvas.offsetTop+(1-pt.y)*canvas.clientHeight/2)+"px";
      }
    },
    update(index:number,rms:boolean,pair:boolean,relief:boolean) {
      if (index===last && rms===lastRms && lastPair===pair && lastRelief===relief) return;
      last=index; lastRms=rms; lastPair=pair; lastRelief=relief;
      // Fixed endpoints per source so an actual release fades into silence.
      const limit=pair ? .12 : 1;
      key.classList.toggle("rms",rms);
      low.textContent=rms ? "0" : "−"+limit;
      high.textContent=(rms ? "" : "+")+limit+" Pa"+(rms ? " RMS" : "");
      const data=sample(index,rms,pair);
      const palette=rms ? power : signed;
      for (let i=0;i<data.length;i++) {
        const p=data[i]!;
        const magnitude=Math.sqrt(Math.min(1,Math.abs(p)/limit));
        // Exaggerated ordinate on the pressure graph, never air displacement.
        positions.setY(i,relief ? Math.sign(p)*magnitude*.18 : 0);
        const t=rms ? magnitude : .5+.5*Math.sign(p)*magnitude;
        const color=palette[Math.round(t*512)]!;
        colors.setXYZ(i,color.r,color.g,color.b);
      }
      for(const {attribute,indices} of guides){
        indices.forEach((k,i)=>attribute.copyAt(i,positions,k));
        attribute.needsUpdate=true;
      }
      positions.needsUpdate=colors.needsUpdate=true;
    },
  };
}
