// Studio model, metres. Origin at the middle of the lip of the white
// keys. +x is treble, +y is up. The keyboard extends towards negative z.
import * as T from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
export const v = (x=0,y=0,z=0)=>new T.Vector3(x,y,z);
export const up=v(0,1,0);
export const tau=2*Math.PI;
export const material=(color:number,roughness=.42,metalness=0)=>
  new T.MeshStandardMaterial({color,roughness,metalness});
export function group(parent:T.Object3D) {
  const g=new T.Group();
  parent.add(g);
  return g;
}
export function mesh(g:T.Object3D,shape:T.BufferGeometry,mat:T.Material,shadow=true) {
  const m=new T.Mesh(shape,mat);
  m.receiveShadow=true; m.castShadow=shadow;
  g.add(m);
  return m;
}

// Fraction of cosine-weighted sky obscured by a spherical pad, in the
// receiver plane. For pad radius r and centre height h the projected
// solid angle / pi is (r/h)^2 (1 + (distance/h)^2)^(-3/2). Only the
// diffuse fill is lost. The directional source has its own shadow map.
// Clip each footprint against its own moving face before projecting it.
export function padShade(parent:T.Group,capacity:number){
  const n=96,pixels=new Uint8Array(4*n*n);
  for(let i=0;i<n*n;i++){
    const d=8*Math.hypot((i%n+.5)/n-.5,(Math.floor(i/n)+.5)/n-.5);
    const edge=1-T.MathUtils.smoothstep(d,3,4);
    pixels[i*4+3]=Math.round(255*edge/(1+d*d)**1.5);
  }
  const map=new T.DataTexture(pixels,n,n);
  map.magFilter=map.minFilter=T.LinearFilter;map.needsUpdate=true;
  const attr=(width:number)=>new T.BufferAttribute(new Float32Array(capacity*4*width),width)
    .setUsage(T.DynamicDrawUsage);
  const position=attr(3),color=attr(4),uv=attr(2);
  const g=new T.BufferGeometry();
  g.setAttribute("position",position);g.setAttribute("color",color);g.setAttribute("uv",uv);
  const triangles=[];
  for(let i=0;i<4*capacity;i+=4)triangles.push(i,i+1,i+2,i+2,i+1,i+3);
  g.setIndex(triangles);
  const m=mesh(parent,g,new T.MeshBasicMaterial({map,vertexColors:true,transparent:true,
    depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1}),false);
  m.frustumCulled=false;m.receiveShadow=false;m.raycast=()=>{};
  let count=0;
  function patch(p:T.Vector3,r:number,height:number,pivotZ:number,s:number,c:number,
                 left:number,right:number,back:number,front:number){
    const dz=p.z-pivotZ;
    const h=p.y*c+dz*s-height;
    if(h<=0||h>r*6)return;
    const z=dz*c-p.y*s,reach=4*Math.max(h,r);
    const l=Math.max(left,p.x-reach),a=Math.max(back,z-reach);
    const b=Math.min(right,p.x+reach),t=Math.min(front,z+reach);
    if(l>=b||a>=t)return;
    const opacity=.65*Math.min(1,(r/h)**2)*T.MathUtils.smoothstep(h/r,0,.7)
      *(1-T.MathUtils.smoothstep(h/r,4,6));
    for(let j=0;j<4;j++){
      const x=j&1?b:l,d=j&2?a:t;
      position.setXYZ(count,x,height*c-d*s,pivotZ+d*c+height*s);
      uv.setXY(count,.5+.5*(x-p.x)/reach,.5+.5*(d-z)/reach);
      color.setXYZW(count,1,1,1,opacity);
      count++;
    }
  }
  function finish(){
    g.setDrawRange(0,6*count/4);
    for(const a of [position,color,uv]){
      a.clearUpdateRanges();a.addUpdateRange(0,count*a.itemSize);a.needsUpdate=true;
    }
    m.visible=count>0;
    count=0;
  }
  return {patch,finish};
}
export function box(g:T.Object3D,m:T.Material,x:number,y:number,z:number,w:number,h:number,d:number,r=0) {
  const item=mesh(g,r?new RoundedBoxGeometry(w,h,d,1,r):new T.BoxGeometry(w,h,d),m);
  item.position.set(x,y,z);
  return item;
}
export function peg(g:T.Object3D,m:T.Material,a:T.Vector3,b:T.Vector3,r:number,t=r,n=10) {
  const u=b.clone().sub(a);
  const item=mesh(g,new T.CylinderGeometry(t,r,u.length(),n),m);
  item.quaternion.setFromUnitVectors(up,u.normalize());
  item.position.lerpVectors(a,b,.5);
  return item;
}
export function bead(g:T.Object3D,m:T.Material,p:T.Vector3,a:number,b=a,c=a,n=14) {
  const item=mesh(g,new T.SphereGeometry(1,n,Math.max(6,n/2)),m);
  item.scale.set(a,b,c); item.position.copy(p);
  return item;
}
export function line(g:T.Object3D,m:T.Material,points:T.Vector3[],r:number,n=8,detail=2) {
  return mesh(g,new T.TubeGeometry(new T.CatmullRomCurve3(points),points.length*detail,r,n),m);
}
export function section(g:T.Object3D,m:T.Material,points:number[][],y:number,height:number,edge=.001,
                        bores:ReadonlyArray<readonly [number,number,number]>=[],
                        openings:ReadonlyArray<ReadonlyArray<readonly [number,number]>>=[]) {
  const s=new T.Shape(points.map(([x,z])=>new T.Vector2(x!,-z!)));
  s.closePath();
  for(const outline of openings)s.holes.push(new T.Path(outline.map(([x,z])=>new T.Vector2(x,-z))));
  for(const [x,z,r] of bores){
    const core=new T.Path();
    core.absarc(x,-z,r,0,tau,true);
    s.holes.push(core);
  }
  const geo=new T.ExtrudeGeometry(s,{depth:height-2*edge,bevelEnabled:edge>0,
    steps:1,curveSegments:32,bevelSize:edge,bevelThickness:edge,bevelSegments:3});
  geo.rotateX(-Math.PI/2);geo.translate(0,y+edge,0);
  return mesh(g,geo,m);
}
// Draw a rounded rectangular cross-section along a vertical profile.
// Radius varies along the same surface, including the shoulder fillets.
export function moulding(g:T.Group,m:T.Material,profile:number[][],power=9,segments=48){
  const surface=loft(g,m,profile.length,segments);
  const pos=surface.item.geometry.getAttribute("position");
  for(const [j,row] of profile.entries()){
    const [height,w,d=w,z=0]=row;
    for(let i=0;i<segments;i++){
      const c=Math.cos(tau*i/segments),s=Math.sin(tau*i/segments);
      const k=Math.pow(Math.abs(c)**power+Math.abs(s)**power,-1/power);
      pos.setXYZ(j*segments+i,w!*c*k,height!,z-d!*s*k);
    }
  }
  surface.finish();
  return surface.item;
}
export function rim(g:T.Group,m:T.Material,p:T.Vector3,r:number,t:number,axis=up,n=56) {
  const ring=mesh(g,new T.TorusGeometry(r,t,10,n),m);
  ring.quaternion.setFromUnitVectors(v(0,0,1),axis);
  ring.position.copy(p);
  return ring;
}
// Batch static geometry by finish. Keep only matrices for what actually
// moves. A part may also have a child assembled relative to a pivot.
export function bake(g:T.Group) {
  const batches=new Map<T.Material,T.BufferGeometry[]>();
  g.updateWorldMatrix(true,true);
  const from=g.matrixWorld.clone().invert();
  g.traverse(o=>{
    if(!(o instanceof T.Mesh))return;
    const mat=o.material as T.Material;
    const geo:T.BufferGeometry=o.geometry;
    // Preserve shared cylinder and sphere vertices in the large hardware
    // batches. Only the unindexed cut and bevel faces need an identity map.
    if(!geo.index)geo.setIndex(Array.from({length:geo.getAttribute("position").count},(_,i)=>i));
    geo.applyMatrix4(new T.Matrix4().multiplyMatrices(from,o.matrixWorld));
    geo.clearGroups();
    if(!geo.getAttribute("uv"))geo.setAttribute("uv",new T.BufferAttribute(new Float32Array(2*geo.getAttribute("position").count),2));
    if(!batches.has(mat))batches.set(mat,[]);
    batches.get(mat)!.push(geo);
  });
  g.clear();
  for(const [m,parts] of batches) {
    const geo=mergeGeometries(parts);
    if(!geo) throw new Error("Incompatible piano parts");
    mesh(g,geo,m);
    for(const part of parts)part.dispose();
  }
}

export function drawing(w:number,h:number,draw:(p:CanvasRenderingContext2D)=>void) {
  const c=document.createElement("canvas");
  c.width=w; c.height=h;
  draw(c.getContext("2d")!);
  const t=new T.CanvasTexture(c);
  t.colorSpace=T.SRGBColorSpace; t.anisotropy=8;
  return t;
}

export function grain(base:number,scale:number,height:number,rough=.37,boards=false) {
  const mat=material(0xffffff,rough);
  mat.map=drawing(1024,512,p=>{
    const data=p.createImageData(1024,512);
    const rgb=[(base>>>16)&255,(base>>>8)&255,base&255];
    // Each harmonic has an integer number of cycles in the tile. One
    // row advances two of the 1024 angular samples. Wrap before lookup.
    const phase=Float64Array.from({length:1024},(_,x)=>x*tau/1024);
    const sin=phase.map(Math.sin),cos=phase.map(Math.cos);
    const porePhase=phase.map(u=>Math.cos(u*5));
    const poreS=porePhase.map(Math.sin),poreC=porePhase.map(Math.cos);
    const curlS=sin.map(Math.sin),curlC=sin.map(Math.cos);
    for(let y=0;y<512;y++) {
      const t=y*tau/512;
      // Put the gaps between planks in the mip chain. Subpixel coplanar
      // boxes here cause sparkling lines from the far end of the room.
      const plank=boards?(y%64===0?.53:.97+.075*Math.sin(7*Math.floor(y/64))):1;
      const warmth=.044*Math.sin(3*t),row=2*y;
      const pSin=Math.sin(t*182),pCos=Math.cos(t*182),cSin=Math.sin(14*t),cCos=Math.cos(14*t);
      for(let x=0;x<1024;x++) {
        const h=62*t+3*sin[(3*row+x)&1023]!+.48*sin[(8*row+2*x)&1023]!+.42*cos[(5*x-2*row)&1023]!;
        const c=Math.max(0,Math.cos(h)),fourth=c*c*c*c;
        const late=fourth*fourth*c;
        const pore=(pSin*poreC[x]!+pCos*poreS[x]!)*cos[(51*row-3*x)&1023]!;
        const curl=cCos*curlC[x]!-cSin*curlS[x]!;
        const light=plank*(.971-.14*late+.023*pore+warmth+.025*curl);
        const k=(x+y*1024)*4;
        for(let j=0;j<3;j++)data.data[k+j]=rgb[j]!*light;
        data.data[k+3]=255;
      }
    }
    p.putImageData(data,0,0);
  });
  mat.map.wrapS=mat.map.wrapT=T.RepeatWrapping;
  mat.map.repeat.set(scale,height);
  return mat;
}

export function finishes(){
  const lacquer=new T.MeshPhysicalMaterial({color:0x0d1115,metalness:.19,roughness:.16,
    clearcoat:1,clearcoatRoughness:.065,reflectivity:.78});
  const ebony=new T.MeshPhysicalMaterial({color:0x141414,roughness:.29,clearcoat:.55,clearcoatRoughness:.21});
  const plate=material(0xe4a95b,.31,.74);
  const brass=material(0xfad48a,.19,.89);
  const bronze=material(0x965121,.36,.72);
  const copper=material(0xe59555,.35,.62);
  const steel=material(0xcdd7db,.29,.74);
  const wire=material(0xc6c9bf,.33,.6);
  const felt=material(0x981c22,.89), ivory=material(0xfff3d9,.32);
  const spruce=grain(0xe6b473,1.8,2.5), walnut=grain(0x945633,1,1);
  const maple=material(0xdcad7d,.46), crown=material(0xf4ddaf,.86);
  const dark=material(0x211b18,.53), forest=material(0x144239,.92);
  return {lacquer,ebony,plate,brass,bronze,copper,steel,wire,felt,ivory,spruce,walnut,maple,crown,dark,forest};
}
export type Finishes=ReturnType<typeof finishes>;

// A generated high dynamic range studio, in linear colour. Narrow soft
// boxes and ceiling ribbons must stay visible in the black French polish.
export function studio() {
  const w=1024,h=512,a=new Uint16Array(w*h*4);
  // Each soft box is separable in azimuth and elevation. Sample each
  // axis once, including the seam at ±pi, before assembling the HDR map.
  function panel(center:number,level:number,width:number,depth:number,gain:number,power=6) {
    const az=Float64Array.from({length:w},(_,x)=>{
      const d=(x/w-.5)*tau-center;
      return gain*Math.exp(-((Math.atan2(Math.sin(d),Math.cos(d))/width)**power));
    });
    const el=Float64Array.from({length:h},(_,y)=>Math.exp(-((((y/h-.5)*Math.PI-level)/depth)**power)));
    return (x:number,y:number)=>az[x]!*el[y]!;
  }
  const amber1=panel(.84,.36,.077,.67,3),amber2=panel(-.45,.54,.27,.48,2.3);
  const amber3=panel(-1.5,.06,1.1,.037,1.4),amber4=panel(2.78,.32,.15,.5,2.2);
  const sky1=panel(1.86,.22,.32,.61,3),sky2=panel(-2.4,.5,.094,.58,1.63,2);
  const sky3=panel(.18,.75,.6,.035,3.6),sky4=panel(.06,.105,.8,.032,1.15);
  // Light coming back from the soundboard and the maple floor. The
  // open lid faces below the horizon. Let that return follow its normal
  // and the viewer instead of painting a highlight on the underside.
  const board=panel(-2.39,-.67,.15,.12,.83,2),floor=panel(-.74,-.24,.085,.21,.31,2);
  const reveal=panel(-.58,-.15,.019,.44,.95),returnLight=panel(-1.93,-.56,.18,.22,.48,2);
  const ceiling=Float64Array.from({length:w},(_,x)=>.6+.4*Math.cos(6*(x/w-.5)*tau));
  for(let y=0;y<h;y++){
    const el=(y/h-.5)*Math.PI;
    const base=.047+.18*Math.max(0,Math.sin(el));
    const lamp=12*Math.exp(-(((el-1.16)/.13)**4));
    for(let x=0;x<w;x++){
      const amber=amber1(x,y)+amber2(x,y)+amber3(x,y)+amber4(x,y)+board(x,y)+floor(x,y);
      const sky=sky1(x,y)+sky2(x,y)+sky3(x,y)+sky4(x,y)+reveal(x,y)+returnLight(x,y);
      const light=lamp*ceiling[x]!;
      const i=(x+w*y)*4;
      a[i]=T.DataUtils.toHalfFloat(base+light+amber+sky*.65);
      a[i+1]=T.DataUtils.toHalfFloat(base+light*.98+.69*amber+.81*sky);
      a[i+2]=T.DataUtils.toHalfFloat(base*1.3+light*.86+.39*amber+sky);
      a[i+3]=T.DataUtils.toHalfFloat(1);
    }
  }
  const t=new T.DataTexture(a,w,h,T.RGBAFormat,T.HalfFloatType);
  t.mapping=T.EquirectangularReflectionMapping;
  t.magFilter=t.minFilter=T.LinearFilter;
  t.needsUpdate=true;
  return t;
}

// Loft successive elliptical cross-sections. Rings are shared, so light
// rolls around the part. The model supplies tangent frames on each stroke.
export function loft(g:T.Object3D,mat:T.Material,count:number,segments=16) {
  const geo=new T.BufferGeometry();
  const p=new T.BufferAttribute(new Float32Array(count*segments*3),3).setUsage(T.DynamicDrawUsage);
  const uv=new T.BufferAttribute(new Float32Array(count*segments*2),2);
  const cells:number[]=[];
  for(let j=0;j<count;j++) for(let i=0;i<segments;i++) {
    const a=j*segments+i,b=j*segments+(i+1)%segments;
    uv.setXY(a,i/segments,j/(count-1));
    if(j)cells.push(a-segments,b-segments,a,a,b-segments,b);
  }
  geo.setIndex(cells);geo.setAttribute("position",p);geo.setAttribute("uv",uv);
  const item=mesh(g,geo,mat);
  item.frustumCulled=false;
  function ring(j:number,c:T.Vector3,right:T.Vector3,top:T.Vector3,w:number,h:number,
                pad?:(x:number,y:number,z:number)=>number) {
    for(let i=0;i<segments;i++){
      const f=w*Math.cos(tau*i/segments), d=h*Math.sin(tau*i/segments);
      const x=c.x+right.x*f+top.x*d,y=c.y+right.y*f+top.y*d,z=c.z+right.z*f+top.z*d;
      p.setXYZ(j*segments+i,x,pad?pad(x,y,z):y,z);
    }
  }
  function finish(){
    p.needsUpdate=true;
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
  }
  return {item,ring,finish};
}

export function bar(g:T.Object3D,m:T.Material,a:T.Vector3,b:T.Vector3,w:number,h:number,edge=.001) {
  const c=a.clone().lerp(b,.5);
  const o=box(g,m,c.x,c.y,c.z,w,h,a.distanceTo(b),edge);
  o.quaternion.setFromUnitVectors(v(0,0,1),b.clone().sub(a).normalize());
  return o;
}

export function assemble(parent:T.Object3D,build:(g:T.Group)=>void) {
  const g=group(parent);
  build(g);bake(g);return g;
}
