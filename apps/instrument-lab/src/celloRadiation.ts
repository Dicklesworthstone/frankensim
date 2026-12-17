import * as T from "three";
import { type Air, pressureGrid } from "./celloAcoustics";

// A radial slice of the front half-space at bridge height. Vertices are
// in metres, including the one-metre contour and the three microphones.
export function radiation(air:Air, origin:T.Vector3) {
  const root=new T.Group();
  root.position.copy(origin);
  const span=Math.PI*.41;
  const angles=Array.from({length:121},(_,i)=>(i-60)*span/60);
  const radii=Array.from({length:121},(_,i)=>.12+i*.01);
  const sample=pressureGrid(air,radii,angles);
  const xyz:number[]=[], triangles:number[]=[];
  const point=(r:number,t:number)=>new T.Vector3(r*Math.sin(t),0,r*Math.cos(t));
  for (let j=0;j<radii.length;j++) for (let i=0;i<angles.length;i++) {
    const k=j*angles.length+i;
    xyz.push(...point(radii[j]!,angles[i]!).toArray());
    if (j && i) triangles.push(k,k-1,k-angles.length,k-angles.length,k-1,k-angles.length-1);
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(xyz,3));
  const colors=new T.BufferAttribute(new Float32Array(xyz.length),3);
  colors.setUsage(T.DynamicDrawUsage);
  g.setAttribute("color",colors);
  g.setIndex(triangles);
  root.add(new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false})));
  function guide(points:T.Vector3[],opacity:number) {
    const line=new T.Line(new T.BufferGeometry().setFromPoints(points),new T.LineBasicMaterial({
      color:0xcaeeff, transparent:true, opacity, depthWrite:false,
    }));
    line.position.y=.003;
    root.add(line);
  }
  for (const r of [.25,.50,.75,1,1.25]) guide(angles.map(t=>point(r,t)),r===1 ? .68 : .18);
  const mics=Array.from(document.querySelectorAll<HTMLElement>(".mics button")).map((button,i)=>{
    const t=(i-1)*Math.PI/4;
    guide([point(.12,t),point(1.32,t)],.33);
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
  const signed=ramp([0x54d3ff,0x2067d0,0x0c1927,0xce5a30,0xffdc72]);
  const power=ramp([0x0c1927,0x2254ae,0x21b4bf,0xffdf76]);
  let last=-1, lastRms=false, lastPair=false;
  return {
    root,
    project(camera:T.Camera,canvas:HTMLCanvasElement) {
      for (const {button,at} of mics) {
        const pt=at.clone().project(camera);
        button.style.left=(canvas.offsetLeft+(1+pt.x)*canvas.clientWidth/2)+"px";
        button.style.top=(canvas.offsetTop+(1-pt.y)*canvas.clientHeight/2)+"px";
      }
    },
    update(index:number,rms:boolean,pair:boolean) {
      if (index===last && rms===lastRms && lastPair===pair) return;
      last=index; lastRms=rms; lastPair=pair;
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
        const t=rms ? magnitude : .5+.5*Math.sign(p)*magnitude;
        const color=palette[Math.round(t*512)]!;
        colors.setXYZ(i,color.r,color.g,color.b);
      }
      colors.needsUpdate=true;
    },
  };
}
