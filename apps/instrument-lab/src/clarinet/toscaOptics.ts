import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type {Geometry} from "./engine";

// End-to-end grain in the local coordinates of the lathe. The winding
// determines the tangent direction. Sample periodic fibres on a cylinder
// to avoid a seam, with a separate, sparser set of interrupted pores.
// This is optical relief only. No length, hole profile or roughness
// in the acoustic calculation is taken from this finish.
export function polish(jacket:T.MeshStandardMaterial){
  const w=512,h=1024;
  const raw=new Float32Array(w*h),rgb=new Uint8Array(w*h*4);
  let seed=0x5ce45;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
  const fibre=Float32Array.from({length:w},()=>random()-.5);
  for(let j=0;j<h;j++){
    const wave=Math.sin(j*.043)+.33*Math.sin(j*.187);
    for(let i=0;i<w;i++){
      const a=i*Math.PI/256;
      const shift=wave+2.5*Math.sin(3*a+j*.013)+.87*Math.sin(9*a-j*.027);
      const u=i+shift,left=Math.floor(u);
      const small=T.MathUtils.lerp(fibre[left&511]!,fibre[(left+1)&511]!,u-left);
      const figure=.63*Math.cos(17*u*2*Math.PI/w+Math.sin(a*13+j*.009))+.29*Math.sin(5*a+.004*j);
      raw[j*w+i]=.32*figure+small+.09*(random()-.5);
    }
  }
  for(let k=0;k<6300;k++){
    const x=Math.floor(random()*w),y=Math.floor(random()*h),len=2+random()*14;
    for(let j=0;j<len && y+j<h;j++){
      const i=(y+j)*w+x;
      raw[i]=raw[i]!-.64*Math.sin(j*Math.PI/len);
    }
  }
  const rough=new Uint8Array(rgb.length);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const k=j*w+i;
    const dx=raw[j*w+((i-1)&511)]!-raw[j*w+((i+1)&511)]!;
    const dy=raw[j?k-w:k]!-raw[j<h-1?k+w:k]!;
    rgb.set([128+dx*31,128+dy*12,254,255],4*k);
    rough.set([255,T.MathUtils.clamp(179-61*raw[k]!,100,249),255,255],4*k);
  }
  function wrap(bytes:Uint8Array<ArrayBuffer>){
    const t=new T.DataTexture(bytes,w,h);
    t.wrapS=T.RepeatWrapping;
    t.magFilter=T.LinearFilter;
    t.minFilter=T.LinearMipmapLinearFilter;
    t.generateMipmaps=t.needsUpdate=true;
    return t;
  }
  const lacquer=new T.MeshPhysicalMaterial();
  T.MeshStandardMaterial.prototype.copy.call(lacquer,jacket);
  // Standard.copy replaces defines. Preserve Three's physical shader on
  // the WebGL path as well as the clearcoat binding in FrankenThreeD.
  lacquer.defines={STANDARD:"",PHYSICAL:""};
  lacquer.clearcoat=.32;lacquer.clearcoatRoughness=.17;
  lacquer.normalMap=wrap(rgb);lacquer.roughnessMap=wrap(rough);
  lacquer.normalScale.setScalar(.13);
  return lacquer;
}

// Engraved bands and hand screws are an interpretation of the exterior.
// Pack these stationary details together by finish for a single shadow pass.
export function engraving(group:T.Group,p:Geometry,tip:number,bell:number){
  const warm:T.BufferGeometry[]=[],silver:T.BufferGeometry[]=[];
  const shift=p.barrelSpan*1000-28.9;
  for(const [x,r,width] of [[2-p.socket*1000,16.7,3],
    [(p.barrelSpan+p.socket)*1000-2,16.7,3],[237+shift,16.2,5],
    [472+shift,18.1,4],[bell-2.3,36.5,3.5]] as const){
    for(const sign of [-1,1]){
      warm.push(new T.TorusGeometry(r,.075,6,100).rotateY(Math.PI/2).translate(x+sign*width*.235,0,0));
    }
    const count=x>bell-3?120:60;
    const path=Array.from({length:count*6},(_,i)=>{
      const a=Math.PI*i/(3*count);
      return new T.Vector3(x+.32*Math.sin(count*a),r*Math.sin(a),r*Math.cos(a));
    });
    silver.push(new T.TubeGeometry(new T.CatmullRomCurve3(path,true),path.length,.086,5,true));
  }
  for(const x of [tip+39,tip+56]){
    const profile=[new T.Vector2(2,0),new T.Vector2(2.4,.32),new T.Vector2(2.4,2.24),new T.Vector2(2.15,2.52),new T.Vector2(0,2.52)];
    warm.push(new T.LatheGeometry(profile,52).rotateX(Math.PI/2).translate(x,-15,8.4));
    for(let j=0;j<28;j++){
      const a=Math.PI*j/14;
      warm.push(new T.CylinderGeometry(.092,.092,1.92,5)
        .rotateX(Math.PI/2).translate(x+2.4*Math.cos(a),-15+2.4*Math.sin(a),9.68));
    }
    // Filigree follows the ligature, leaving the open space between
    // bands intact. A broad and a hairline edge catch different lights.
    for(const side of [-1,1]){
      warm.push(new T.TorusGeometry(14.14,.087,6,84).rotateY(Math.PI/2).translate(x+side*.98,0,0));
    }
  }
  for(const [pieces,color] of [[warm,0xd8983f],[silver,0x72747a]] as const){
    const mesh=new T.Mesh(mergeGeometries(pieces),new T.MeshStandardMaterial({color,metalness:.89,roughness:.21}));
    mesh.castShadow=mesh.receiveShadow=true;
    group.add(mesh);
  }
}
