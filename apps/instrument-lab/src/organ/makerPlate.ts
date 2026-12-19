import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";

// The gilded cuts in the fired enamel share a mask with the normal map.
// Blur the cut depth only. The edges of the leaf stay sharp under magnification.
function inscription() {
  const w=2048,h=512;
  function surface(){
    const c=document.createElement("canvas");
    c.width=w;c.height=h;
    return c.getContext("2d")!;
  }
  const mask=surface(),ink=surface(),relief=surface();
  mask.fillStyle="#fff";
  mask.font="bold italic 284px Georgia, 'Times New Roman', serif";
  mask.textAlign="center";mask.textBaseline="middle";
  mask.fillText("FrankenSim",w/2,265,1490);
  // Hand-drawn split palmettes on each side of the inscription.
  for(const x of [0,w]){
    mask.save();mask.translate(x,0);if(x)mask.scale(-1,1);
    for(const y of [0,h]){
      mask.save();mask.translate(0,y);if(y)mask.scale(1,-1);
      mask.beginPath();mask.moveTo(163,136);
      mask.bezierCurveTo(201,30,265,76,318,49);
      mask.bezierCurveTo(278,103,219,60,163,136);mask.fill();
      mask.beginPath();mask.moveTo(202,129);
      mask.bezierCurveTo(266,118,231,75,280,103);
      mask.bezierCurveTo(253,103,242,137,202,129);mask.fill();
      mask.restore();
    }
    mask.restore();
  }
  for(const y of [52,h-52]){
    mask.beginPath();mask.moveTo(326,y);mask.lineTo(934,y-5);
    mask.lineTo(1024,y-18);mask.lineTo(1114,y-5);mask.lineTo(w-326,y);
    mask.lineTo(1114,y+5);mask.lineTo(1024,y+18);mask.lineTo(934,y+5);mask.fill();
  }
  const wash=ink.createLinearGradient(0,0,0,h);
  wash.addColorStop(0,"#020921");wash.addColorStop(.43,"#07324d");
  wash.addColorStop(.8,"#051638");wash.addColorStop(1,"#050921");
  ink.fillStyle=wash;ink.fillRect(0,0,w,h);
  ink.strokeStyle="#55bbb952";ink.lineWidth=1.8;
  for(let i=-8;i<60;i++){
    ink.beginPath();ink.ellipse(i*40,h/2,186,215,0,0,2*Math.PI);ink.stroke();
  }
  ink.shadowColor="#010312";ink.shadowOffsetY=6;ink.shadowBlur=9;
  ink.drawImage(mask.canvas,0,0);
  mask.globalCompositeOperation="source-in";
  const leaf=mask.createLinearGradient(0,120,0,406);
  leaf.addColorStop(0,"#ffdf81");leaf.addColorStop(.4,"#fff3ba");
  leaf.addColorStop(.8,"#e49b39");leaf.addColorStop(1,"#ffe99a");
  mask.fillStyle=leaf;mask.fillRect(0,0,w,h);
  ink.shadowBlur=ink.shadowOffsetY=0;ink.drawImage(mask.canvas,0,0);
  relief.filter="blur(4px)";relief.drawImage(mask.canvas,0,0);
  const cut=relief.getImageData(0,0,w,h).data;
  const pixels=relief.createImageData(w,h),n=pixels.data;
  const rgba=new DataView(n.buffer,n.byteOffset,n.byteLength);
  for(let k=0;k<n.length;k+=4){
    const gx=(cut[k+11]??0)-(cut[k-5]??0);
    const gy=(cut[k+3-w*8]??0)-(cut[k+3+w*8]??0);
    if(gx===0 && gy===0){
      // Flat enamel has s=127 exactly. DataView writes RGBA in big-endian order.
      rgba.setUint32(k,0x8080ffff);
      continue;
    }
    const dx=gx*.014,dy=gy*.014;
    const s=127/Math.sqrt(1+dx*dx+dy*dy);
    n[k]=128+dx*s;n[k+1]=128+dy*s;n[k+2]=128+s;n[k+3]=255;
  }
  relief.putImageData(pixels,0,0);
  const map=new T.CanvasTexture(ink.canvas),normalMap=new T.CanvasTexture(relief.canvas);
  map.colorSpace=T.SRGBColorSpace;
  map.anisotropy=normalMap.anisotropy=8;
  return new T.MeshPhysicalMaterial({map,normalMap,roughness:.4,metalness:.22,
    clearcoat:.21,clearcoatRoughness:.23});
}

export function makerPlate(){
  const group=new T.Group();
  const brass=new T.MeshStandardMaterial({color:0xe9ac4c,metalness:.85,roughness:.25});
  const silver=new T.MeshStandardMaterial({color:0xd7e5ec,metalness:.9,roughness:.22});
  const bronze=new T.MeshStandardMaterial({color:0x693217,metalness:.74,roughness:.38});
  const jewel=new T.MeshPhysicalMaterial({color:0x00a19c,metalness:.32,roughness:.14,
    clearcoat:.95,clearcoatRoughness:.09,emissive:0x002f32});
  const batch=new Map<T.Material,T.BufferGeometry[]>();
  function set(m:T.Material,g:T.BufferGeometry,x:number,y:number,z:number){
    const list=batch.get(m)??[];
    list.push(g.translate(x,y,z));batch.set(m,list);
  }
  // Scalloped shoulders and bowed centre, framed in stepped cast metal.
  function outline(s:number){
    const path=new T.Shape();
    path.moveTo(-.65*s,0);
    for(const sign of [s,-s]){
      const q=sign;
      path.bezierCurveTo(-.65*q,.072*q,-.566*q,.070*q,-.545*q,.145*q);
      path.lineTo(-.168*q,.145*q);
      path.quadraticCurveTo(0,.19*q,.168*q,.145*q);
      path.lineTo(.545*q,.145*q);
      path.bezierCurveTo(.566*q,.070*q,.65*q,.072*q,.65*q,0);
    }
    path.closePath();return path;
  }
  for(const [m,s,z,b] of [[bronze,1.035,.002,.012],[brass,1,.021,.009],[silver,.942,.037,.004]] as const){
    set(m,new T.ExtrudeGeometry(outline(s),{depth:.01,bevelSegments:4,bevelThickness:b,bevelSize:b}),0,0,z);
  }
  const face=new T.ShapeGeometry(outline(.919),32),uv=face.getAttribute("uv"),p=face.getAttribute("position");
  for(let i=0;i<p.count;i++)uv.setXY(i,.5+p.getX(i)/1.2,.5+p.getY(i)/.31);
  set(inscription(),face,0,0,.052);
  for(const s of [-1,1]){
    const x=s*.509;
    set(brass,new T.TorusGeometry(.055,.009,12,48).scale(.84,1,1),x,0,.056);
    set(silver,new T.TorusGeometry(.041,.004,10,48).scale(.84,1,1),x,0,.061);
    const stone=new T.OctahedronGeometry(.04,1).scale(.84,1,.72).rotateZ(.16);
    stone.computeVertexNormals();
    set(jewel,stone,x,0,.065);
    for(let j=0;j<12;j++){
      const a=j*Math.PI/6;
      set(brass,new T.SphereGeometry(.006,12,8),x+.048*Math.cos(a),.057*Math.sin(a),.066);
    }
  }
  for(const [m,parts] of batch) {
    const g=parts.length===1?parts[0]!:mergeGeometries(parts.map(p=>p.index?p.toNonIndexed():p));
    group.add(new T.Mesh(g,m));
  }
  return group;
}
