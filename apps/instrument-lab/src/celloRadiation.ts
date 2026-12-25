import * as T from "three";
import { type Air, pressureGrid } from "./celloAcoustics.ts";

// Interpolate the physical scalar across a triangle *before* applying
// the colour scale. A texel strip gives both renderers the same fine
// contours, without building thousands of line segments every frame.
export function fieldMap(rms:boolean, contours=true, stress=false) {
  const stops=(rms ? [0x061122,0x173988,0x1486a6,0x20debe,0xffdb6e]
    : [0xb0fcff,0x17bfff,0x2043bb,0x091529,0xbb3426,0xff8932,0xffef9e])
    .map(hex=>new T.Color(hex));
  const n=stress ? 4096 : 2049, pixels=new Uint8Array(n*4), white=new T.Color(0xffffff);
  for(let i=0;i<n;i++){
    const raw=i/(n-1)*(rms?1:2)-(rms?0:1);
    // Sample pressure linearly in the mesh. Only the palette compresses
    // dynamic range, so tension and compression still cancel at a seam.
    const value=Math.sign(raw)*(stress ? Math.log1p(150*Math.abs(raw))/Math.log1p(150)
      : Math.sqrt(Math.abs(raw)));
    const t=(rms ? value : .5+.5*value)*(stops.length-1);
    const k=Math.min(stops.length-2,Math.floor(t));
    const ink=stops[k]!.clone().lerp(stops[k+1]!,t-k);
    if(contours){
      const band=Math.abs(value)*10;
      const distance=Math.abs(band-Math.round(band));
      if(band>(stress?1.5:.5) && band<9.5)ink.lerp(white,.32*Math.exp(-((distance/.044)**2)));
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

// The orthographic inset samples the same FE field as the 3D bridge.
// Precompute barycentric weights on the undeformed section once, so
// the miniature changes only when the measured bridge loads change.
export function bridgePixels(points:T.Vector3[],faces:number[],width:number,height:number) {
  const extent=Math.max(...points.map(p=>Math.abs(p.x)));
  const low=Math.min(...points.map(p=>p.z)),high=Math.max(...points.map(p=>p.z));
  const scale=Math.min((width-2)/(2*extent),(height-2)/(high-low));
  const xy=points.map(p=>new T.Vector2(width/2+p.x*scale,height/2-(p.z-(high+low)/2)*scale));
  const tri=new Int32Array(width*height).fill(-1);
  const x=new Float32Array(tri.length),y=x.slice();
  for(let i=0;i<faces.length;i+=3){
    const a=xy[faces[i]!]!,b=xy[faces[i+1]!]!,c=xy[faces[i+2]!]!;
    const det=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    if(!det)continue;
    for(let v=Math.floor(Math.min(a.y,b.y,c.y));v<Math.max(a.y,b.y,c.y);v++)
      for(let u=Math.floor(Math.min(a.x,b.x,c.x));u<Math.max(a.x,b.x,c.x);u++){
        const dx=u+.5-a.x,dy=v+.5-a.y;
        const s=(dx*(c.y-a.y)-dy*(c.x-a.x))/det,t=(dy*(b.x-a.x)-dx*(b.y-a.y))/det;
        if(s<0||t<0||s+t>1)continue;
        const k=v*width+u;
        tri[k]=i;x[k]=s;y[k]=t;
      }
  }
  return (uv:T.BufferAttribute, palette:T.DataTexture, pixels:Uint8ClampedArray)=>{
    const {data,width:n}=palette.image;
    if(!data)throw new Error("Missing bridge palette");
    for(let k=0;k<tri.length;k++){
      const i=tri[k]!;
      if(i<0)continue;
      const a=uv.getX(i);
      const u=a+x[k]!*(uv.getX(i+1)-a)+y[k]!*(uv.getX(i+2)-a);
      const j=4*Math.round((n-1)*T.MathUtils.clamp(u,0,1));
      pixels[4*k]=data[j]!;pixels[4*k+1]=data[j+1]!;pixels[4*k+2]=data[j+2]!;pixels[4*k+3]=255;
    }
  };
}

// Both skins share the same in-plane solve. Keep a sparse set of actual
// nodes so a change of viewpoint never reselects or reorients an arrow.
export function bridgeVectors(mesh:T.Mesh,points:T.Vector3[],thickness:(node:number)=>number) {
  const nodes:number[]=[];
  points.forEach((p,i)=>{
    if(nodes.every(j=>points[j]!.distanceToSquared(p)>.013**2))nodes.push(i);
  });
  const geometry=new T.BufferGeometry(),index:number[]=[];
  const positions=new T.BufferAttribute(new Float32Array(2*nodes.length*7*3),3);
  for(let j=0;j<2*nodes.length;j++){
    const k=j*7;
    index.push(k,k+1,k+2,k+2,k+1,k+3,k+4,k+5,k+6);
  }
  geometry.setAttribute("position",positions.setUsage(T.DynamicDrawUsage));
  geometry.setIndex(index);
  const arrows=new T.Mesh(geometry,new T.MeshBasicMaterial({
    color:0xfff7d3,toneMapped:false
  }));
  arrows.frustumCulled=false;
  mesh.add(arrows);
  return (show:boolean,offset:Float64Array,flex:number,maximum:number)=>{
    arrows.visible=show && maximum>0;
    if(!arrows.visible)return;
    // Limit magnification near rest. All vectors use one length scale.
    const scale=.009/Math.max(40e-9,maximum);
    let k=0;
    for(const side of [-1,1])for(const i of nodes){
      const p=points[i]!,dx=offset[2*i]!,dz=-offset[2*i+1]!;
      const x=p.x+dx*flex,z=p.z+dz*flex,y=p.y+side*(thickness(i)/2+.00012);
      const length=Math.hypot(dx,dz),nx=dx/(length||1),nz=dz/(length||1);
      const l=length*scale,head=Math.min(l*.45,.0023),r=head*.14;
      // Reverse winding on the near skin. A double-sided glyph on the
      // far skin would peek out again through every opening and edge.
      const vertex=(a:number,b:number)=>positions.setXYZ(k++,x+nx*a-side*nz*b,y,z+nz*a+side*nx*b);
      vertex(0,-r);vertex(0,r);vertex(l-head,-r);vertex(l-head,r);
      vertex(l-head,-.51*head);vertex(l-head,.51*head);vertex(l,0);
    }
    positions.needsUpdate=true;
  };
}

// The plate is still the specimen mesh. At subdivision points interpolate
// the scalar field and at original nodes project glyphs along the normal.
export function modalSkin(plate:ReturnType<typeof import("./luthier").plate>){
  const {piece,n,points,smooth,edges}=plate;
  const g=piece.geometry.clone();
  const uv=g.getAttribute("uv") as T.BufferAttribute;
  uv.setUsage(T.DynamicDrawUsage);
  const signed=fieldMap(false), power=fieldMap(true);
  const enamel=new T.MeshStandardMaterial({map:signed,emissive:0xffffff,emissiveMap:signed,
    emissiveIntensity:.31,roughness:.56,side:T.DoubleSide});
  const field=new T.Mesh(g,enamel);
  field.receiveShadow=field.castShadow=true;
  const marked=new Set<string>(), selected:number[]=[];
  for(let i=0;i<n;i++){
    const p=points[i]!;
    const key=Math.round(p.x/.041)+","+Math.round(p.y/.041);
    if(marked.has(key))continue;
    marked.add(key);
    selected.push(i);
  }
  // One batched draw per plate, with a fine shaft and a flared tip.
  const arrows=new T.BufferGeometry(),ix:number[]=[];
  const sides=6, stride=sides*4;
  const shaft=new T.BufferAttribute(new Float32Array(selected.length*stride*3),3);
  const tint=new T.BufferAttribute(new Float32Array(shaft.array.length),3);
  const tangents=selected.map((i,j)=>{
    const normal=smooth[i]!,x=new T.Vector3(0,1,0).cross(normal).normalize();
    const y=normal.clone().cross(x);
    return Array.from({length:sides},(_,k)=>{
      for(let ring=0;ring<3;ring++){
        const a=j*stride+ring*sides+k,b=a-k+(k+1)%sides;
        ix.push(a,b,a+sides,a+sides,b,b+sides);
      }
      const t=k*2*Math.PI/sides;
      return x.clone().multiplyScalar(Math.cos(t)).addScaledVector(y,Math.sin(t));
    });
  });
  arrows.setAttribute("position",shaft.setUsage(T.DynamicDrawUsage));
  arrows.setAttribute("color",tint.setUsage(T.DynamicDrawUsage));
  arrows.setIndex(ix);
  const vectors=new T.Mesh(arrows,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,toneMapped:false}));
  vectors.frustumCulled=false;
  field.add(vectors);
  piece.parent!.add(field);
  field.visible=false;
  const p=new T.Vector3(),gold=new T.Color(0xffed97),blue=new T.Color(0x35d9ff);
  return {
    n,
    visible(on:boolean){piece.visible=!on;field.visible=on;},
    show(speed:Float32Array,start:number,limit:number,rms:boolean,glyphs:boolean){
      enamel.map=enamel.emissiveMap=rms?power:signed;
      for(let i=0;i<n;i++)uv.setXY(i,(rms?0:.5)+speed[start+i]!/(limit*(rms?1:2)),.5);
      for(const [a,b,k] of edges)uv.setXY(k,(uv.getX(a)+uv.getX(b))/2,.5);
      uv.needsUpdate=true;
      vectors.visible=glyphs;
      if(!glyphs)return;
      selected.forEach((node,j)=>{
        const value=speed[start+node]!/limit, size=Math.abs(value);
        const length=.082*size, width=Math.min(1,size*4);
        const color=value<0?blue:gold;
        const origin=points[node]!, normal=smooth[node]!;
        const radii=[.00138,.00138,.005,0];
        for(let ring=0;ring<4;ring++){
          const u=ring===0?0:ring===3?1:.74;
          const z=.003+(value<0 ? 1-u : u)*length;
          for(let k=0;k<sides;k++){
            const index=j*stride+ring*sides+k;
            p.copy(origin).addScaledVector(normal,z).addScaledVector(tangents[j]![k]!,width*radii[ring]!);
            shaft.setXYZ(index,p.x,p.y,p.z);
            const light=.025+.975*u*u;
            tint.setXYZ(index,color.r*light,color.g*light,color.b*light);
          }
        }
      });
      shaft.needsUpdate=tint.needsUpdate=true;
    },
  };
}

// A radial slice of the front half-space at bridge height. Vertices are
// in metres, including the one-metre contour and the three microphones.
export function radiation(origin:T.Vector3) {
  const root=new T.Group();
  root.position.copy(origin);
  const span=Math.PI*.41;
  const angles=Array.from({length:121},(_,i)=>(i-60)*span/60);
  // Include the receivers exactly, so a raised grid line and its
  // distance guide always use the same interpolated pressure.
  const channels=[23,60,97];
  channels.forEach((col,i)=>{angles[col]=(i-1)*Math.PI/4;});
  const radii=Array.from({length:121},(_,i)=>.12+i*.01);
  // Bind the grid with the instrument on the first render. The acoustic
  // time slice can arrive later without changing the GPU scene graph.
  let sample:ReturnType<typeof pressureGrid>|undefined;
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
  // Index the moving surface itself. Each opacity needs just one line
  // draw, and there is no second, potentially stale copy of its heights.
  const guides=new Map<number,number[]>();
  function guide(indices:number[],opacity:number) {
    const pairs=guides.get(opacity) ?? [];
    for(let i=1;i<indices.length;i++)pairs.push(indices[i-1]!,indices[i]!);
    guides.set(opacity,pairs);
  }
  for(let j=0;j<radii.length;j+=1){
    const cm=12+j;
    if(cm%5===0 || j===0 || j===radii.length-1)
      guide(angles.map((_,i)=>j*angles.length+i),cm===100 ? .9 : cm%25===0 ? .38 : .12);
  }
  for(let i=0;i<angles.length;i+=5)if(!channels.includes(i))
    guide(radii.map((_,j)=>j*angles.length+i),.13);
  for(const col of channels)guide(radii.map((_,j)=>j*angles.length+col),.62);
  for(const [opacity,pairs] of guides){
    const grid=new T.BufferGeometry().setAttribute("position",positions).setIndex(pairs);
    const line=new T.LineSegments(grid,new T.LineBasicMaterial({
      color:0xc1eeff, transparent:true, opacity, depthWrite:false,
    }));
    line.position.y=.002;
    root.add(line);
  }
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
      if(!sample?.rebind?.(next))sample=pressureGrid(next,radii,angles);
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
      if(!sample)return;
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
