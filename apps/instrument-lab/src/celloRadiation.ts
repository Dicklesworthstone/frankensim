import * as T from "three";
import { type Air, pressureGrid } from "./celloAcoustics";

// Interpolate the physical scalar across a triangle *before* applying
// the colour scale. A texel strip gives both renderers the same fine
// contours, without building thousands of line segments every frame.
export function fieldMap(rms:boolean, contours=true) {
  const stops=(rms ? [0x061122,0x173988,0x1486a6,0x20debe,0xffdb6e]
    : [0xb0fcff,0x17bfff,0x2043bb,0x091529,0xbb3426,0xff8932,0xffef9e])
    .map(hex=>new T.Color(hex));
  const n=2049, pixels=new Uint8Array(n*4), white=new T.Color(0xffffff);
  for(let i=0;i<n;i++){
    const raw=i/(n-1)*(rms?1:2)-(rms?0:1);
    const value=Math.sign(raw)*Math.sqrt(Math.abs(raw));
    const t=(rms ? value : .5+.5*value)*(stops.length-1);
    const k=Math.min(stops.length-2,Math.floor(t));
    const ink=stops[k]!.clone().lerp(stops[k+1]!,t-k);
    if(contours){
      const band=Math.abs(value)*10;
      const distance=Math.abs(band-Math.round(band));
      if(band>.5 && band<9.5)ink.lerp(white,.36*Math.exp(-((distance/.036)**2)));
    }
    ink.convertLinearToSRGB();
    pixels.set([ink.r*255,ink.g*255,ink.b*255,255],i*4);
  }
  const texture=new T.DataTexture(pixels,n,1);
  texture.colorSpace=T.SRGBColorSpace;
  // A highly stressed element can cross several isolines within a
  // single screen pixel. Integrate the colour ramp over that footprint.
  texture.generateMipmaps=true;
  texture.minFilter=T.LinearMipmapLinearFilter;
  texture.magFilter=T.LinearFilter;
  texture.needsUpdate=true;
  return texture;
}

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
  const uv=new T.BufferAttribute(new Float32Array(xyz.length/3*2),2).setUsage(T.DynamicDrawUsage);
  g.setAttribute("uv",uv);
  g.setIndex(triangles);
  const signed=fieldMap(false),power=fieldMap(true);
  const field=new T.MeshBasicMaterial({map:signed,side:T.DoubleSide,toneMapped:false});
  root.add(new T.Mesh(g,field));
  // Drop the two radial cuts and the far edge to the floor of the
  // graph. The translucent skirt carries only the boundary samples.
  const edge=[
    ...radii.map((_,j)=>j*angles.length),
    ...angles.slice(1).map((_,i)=>(radii.length-1)*angles.length+i+1),
    ...radii.slice(1).map((_,j)=>(radii.length-1-j)*angles.length-1),
  ];
  const wall=new T.BufferGeometry(), indices:number[]=[], wash:number[]=[];
  const side=new T.BufferAttribute(new Float32Array(edge.length*6),3).setUsage(T.DynamicDrawUsage);
  const tint=new T.BufferAttribute(new Float32Array(edge.length*4),2).setUsage(T.DynamicDrawUsage);
  for(let j=0;j<edge.length;j++){
    const k=j*2;
    wash.push(.92,.96,1,.76, .05,.1,.25,.06);
    if(j)indices.push(k-2,k-1,k, k,k-1,k+1);
  }
  wall.setIndex(indices);
  wall.setAttribute("position",side);
  wall.setAttribute("uv",tint);
  wall.setAttribute("color",new T.Float32BufferAttribute(wash,4));
  const signedEdge=fieldMap(false,false),powerEdge=fieldMap(true,false);
  const skirt=new T.Mesh(wall,new T.MeshBasicMaterial({map:signedEdge,side:T.DoubleSide,
    transparent:true,vertexColors:true,toneMapped:false,forceSinglePass:true,depthWrite:false}));
  root.add(skirt);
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
      guide(angles.map((_,i)=>j*angles.length+i),cm===100 ? .9 : cm%25===0 ? .38 : .12);
  }
  for(let i=0;i<angles.length;i+=5)if(!channels.includes(i))
    guide(radii.map((_,j)=>j*angles.length+i),.13);
  for(const col of channels)guide(radii.map((_,j)=>j*angles.length+col),.62);
  const mics=Array.from(document.querySelectorAll<HTMLElement>(".mics button")).map((button,i)=>{
    const t=(i-1)*Math.PI/4;
    // A fixed reference marker for the microphone in the sampling plane.
    return { button, at:point(1,t).add(origin) };
  });
  const key=document.querySelector(".map-key")!;
  const low=document.getElementById("scale-low")!, high=document.getElementById("scale-high")!;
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
      field.map=rms ? power : signed;
      for (let i=0;i<data.length;i++) {
        const p=data[i]!;
        const magnitude=Math.sqrt(Math.min(1,Math.abs(p)/limit));
        // Exaggerated ordinate on the pressure graph, never air displacement.
        positions.setY(i,relief ? Math.sign(p)*magnitude*.18 : 0);
        uv.setXY(i,rms ? p/limit : .5+.5*p/limit,.5);
      }
      for(const {attribute,indices} of guides){
        indices.forEach((k,i)=>attribute.copyAt(i,positions,k));
        attribute.needsUpdate=true;
      }
      skirt.visible=relief;
      if(relief){
        skirt.material.map=rms ? powerEdge : signedEdge;
        edge.forEach((k,j)=>{
          side.copyAt(2*j,positions,k);
          side.setXYZ(2*j+1,positions.getX(k),-.205,positions.getZ(k));
          tint.copyAt(2*j,uv,k);tint.copyAt(2*j+1,uv,k);
        });
        side.needsUpdate=tint.needsUpdate=true;
      }
      positions.needsUpdate=uv.needsUpdate=true;
    },
  };
}
