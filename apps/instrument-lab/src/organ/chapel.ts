import * as T from "three";
import {mergeGeometries} from "three/examples/jsm/utils/BufferGeometryUtils.js";

// Stage dressing, outside the acoustic geometry. The arches and lights
// live behind the organ. A painted lancet repeats in the clerestory.
export function chapel(group:T.Group) {
  const dark=new T.MeshStandardMaterial({color:0x070e17,roughness:.97,envMapIntensity:.08});
  const bronze=new T.MeshStandardMaterial({color:0x392e20,metalness:.53,envMapIntensity:.25});
  const canvas=document.createElement("canvas");
  canvas.width=512;canvas.height=2048;
  const g=canvas.getContext("2d")!;
  g.fillStyle="#081320";g.fillRect(0,0,512,2048);
  g.beginPath();g.moveTo(18,2032);g.lineTo(18,516);
  g.quadraticCurveTo(16,205,256,26);g.quadraticCurveTo(496,205,494,516);
  g.lineTo(494,2032);g.closePath();g.save();g.clip();
  const glass=["#205687","#534076","#9a484a","#183778","#22608c","#df9e52","#779db4","#468bae"];
  for(let y=0;y<50;y++)for(let x=-1;x<7;x++){
    const i=(x+(y%2)*.5)*88, j=y*44;
    g.beginPath();g.moveTo(i,j-41);g.lineTo(i+41,j);g.lineTo(i,j+41);g.lineTo(i-41,j);g.closePath();
    g.fillStyle=glass[Math.floor((1+Math.sin(x*314+y*89))*3.999)]!;g.fill();
  }
  function circle(x:number,y:number,r:number,c:string,w:number) {
    g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.arc(x,y,r,0,6.29);g.stroke();
  }
  // A single rose at the apex and three lancets. Keep the seams of
  // the glass quieter than the illuminated pipes in front of it.
  for(const x of [116,256,396]){
    const y=x===256?608:690;
    g.beginPath();g.moveTo(x-65,2048);g.lineTo(x-65,y+159);
    g.quadraticCurveTo(x-65,y+68,x,y);
    g.quadraticCurveTo(x+65,y+68,x+65,y+159);g.lineTo(x+65,2048);
    g.strokeStyle="#090d22";g.lineWidth=30;g.stroke();
    g.strokeStyle="#ffc26f";g.lineWidth=5;g.stroke();
    for(let j=0;j<4;j++){
      const v=y+195+j*320;
      g.beginPath();g.ellipse(x,v,39,112,0,0,2*Math.PI);
      g.fillStyle="#205daaac";g.fill();
      g.strokeStyle="#a7eaff";g.lineWidth=4;g.stroke();
      circle(x,v,19,"#ffdf8f",16);
    }
  }
  circle(256,405,179,"#08131b",23);circle(256,405,191,"#ffbd62",8);
  for(let i=0;i<12;i++){
    g.save();g.translate(256,405);g.rotate(i*Math.PI/6);
    g.beginPath();g.ellipse(0,102,24,64,0,0,Math.PI*2);
    g.fillStyle=i%2?"#2463b2":"#6ec7ed";g.fill();
    g.lineWidth=6;g.strokeStyle="#ffdf94";g.stroke();g.restore();
  }
  circle(256,405,33,"#fff4c6",23);
  const light=g.createRadialGradient(256,650,20,256,650,1200);
  light.addColorStop(0,"#ffdf9a92");light.addColorStop(.36,"#689dfa57");
  light.addColorStop(.78,"#15447155");light.addColorStop(1,"#0b224100");
  g.fillStyle=light;g.fillRect(0,0,512,2048);
  const reveal=g.createLinearGradient(0,0,512,0);
  reveal.addColorStop(0,"#050b1beb");reveal.addColorStop(.32,"#07102800");
  reveal.addColorStop(.68,"#07102800");reveal.addColorStop(1,"#050b1beb");
  g.fillStyle=reveal;g.fillRect(0,0,512,2048);
  g.restore();
  const vignette=g.createLinearGradient(0,0,0,2048);
  vignette.addColorStop(0,"#04081014");vignette.addColorStop(.35,"#12234a00");
  vignette.addColorStop(.65,"#09193373");vignette.addColorStop(1,"#040917ef");
  g.fillStyle=vignette;g.fillRect(0,0,512,2048);
  const tex=new T.CanvasTexture(canvas);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=8;
  const stained=new T.MeshStandardMaterial({color:0x010205,emissive:0xc1deff,emissiveMap:tex,emissiveIntensity:.58,envMapIntensity:.08});
  const batch=new Map<T.Material,T.BufferGeometry[]>();
  function part(geo:T.BufferGeometry,mat:T.Material,x:number,y:number,z:number){
    const members=batch.get(mat)??[];
    members.push(geo.translate(x,y,z));batch.set(mat,members);
  }
  // Recess the glass between stone piers, clear of the reflecting tin.
  // The diffuse return is much broader than the bright leading seen
  // in the pipes. Bake it on the rear wall in metres, behind the piers.
  const bounce=document.createElement("canvas");
  bounce.width=1000;bounce.height=680;
  const wall=bounce.getContext("2d")!;
  wall.fillStyle="#071021";wall.fillRect(0,0,1000,680);
  wall.translate(500,540);wall.scale(40,-40);
  const washMap=new T.CanvasTexture(bounce);
  washMap.colorSpace=T.SRGBColorSpace;
  const recess=new T.MeshBasicMaterial({map:washMap,toneMapped:false});
  part(new T.BoxGeometry(25,17,.2),recess,0,5,-2.93);
  for(let i=-5;i<=5;i++){
    const x=i*2.12;
    if(i%2!==0){
      wall.save();wall.translate(x,4.75);wall.scale(1,2.12);
      const spill=wall.createRadialGradient(0,0,.22,0,0,2.52);
      spill.addColorStop(0,"#84abd5");spill.addColorStop(.37,"#385685");
      spill.addColorStop(.74,"#26355e61");spill.addColorStop(1,"#15254000");
      wall.fillStyle=spill;wall.fillRect(-2.52,-2.52,5.04,5.04);wall.restore();
      part(new T.PlaneGeometry(1.42,6.6),stained,x,3.65,-2.79);
      part(new T.BoxGeometry(1.7,.105,.43),dark,x,.32,-2.57);
      for(const side of [-1,1]){
        part(new T.CylinderGeometry(.031,.04,5.27,16),bronze,x+.70*side,2.99,-2.73);
        part(new T.BoxGeometry(.12,5.6,.22),dark,x+.78*side,2.82,-2.69);
      }
    }
    // A single pier between adjacent bays. The overlapping pairs had
    // coincident caps and dark seams along the shafts.
    const pier=x+1.06;
    part(new T.CylinderGeometry(.132,.17,7,32),dark,pier,3.5,-2.43);
    for(const y of [.22,5.28]){
      part(new T.CylinderGeometry(.208,.19,.22,32),dark,pier,y,-2.43);
      part(new T.CylinderGeometry(.21,.21,.026,32),bronze,pier,y+.08,-2.43);
    }
    for(const s of [-1,1]) {
      part(new T.CylinderGeometry(.019,.025,5.1,16),bronze,pier+s*.098,2.76,-2.30);
      const arc=new T.QuadraticBezierCurve3(new T.Vector3(x+s*.8,5.35,-2.64),
        new T.Vector3(x+s*.81,6.31,-2.64),new T.Vector3(x,6.94,-2.64));
      part(new T.TubeGeometry(arc,32,.027,6),bronze,0,0,0);
    }
  }
  // Broad, quiet foreground with the shadow of the projecting gallery.
  const mat=new T.MeshStandardMaterial({color:0x141524,roughness:.61,metalness:.72,envMapIntensity:.11});
  const floor=new T.MeshStandardMaterial({color:0x080608,roughness:.84,envMapIntensity:.05});
  part(new T.BoxGeometry(24,.21,26),floor,0,-.132,2);
  // A faint, stretched reflection of each stained window on the oak.
  // Use one set of world-space UVs across the boards, including the gaps.
  // Diffuse the painted reflection across the satin finish. The fine
  // leading would otherwise be as distinct underfoot as in the glass.
  const wash=document.createElement("canvas");
  wash.width=12;wash.height=24;
  const brush=wash.getContext("2d")!;
  brush.imageSmoothingQuality="high";
  brush.drawImage(canvas,0,0,wash.width,wash.height);
  const reflection=new T.CanvasTexture(wash);
  reflection.wrapS=reflection.wrapT=T.MirroredRepeatWrapping;
  reflection.colorSpace=T.SRGBColorSpace;reflection.anisotropy=8;
  mat.emissive.setHex(0x8fb4f1);mat.emissiveIntensity=.28;mat.emissiveMap=reflection;
  for(let i=-21;i<=21;i++){
    const board=new T.BoxGeometry(.567,.025,25.9);
    const pos=board.getAttribute("position"),uv=board.getAttribute("uv");
    for(let j=0;j<pos.count;j++){
      const z=pos.getZ(j)+2;
      uv.setXY(j,(pos.getX(j)+i*.57+.15*z)/4.24,-z/8.7);
    }
    part(board,mat,i*.57,-.016,2);
  }
  part(new T.BoxGeometry(8.57,.105,1.85),floor,0,.012,.25);
  part(new T.BoxGeometry(8.58,.016,.048),bronze,0,.024,1.194);
  // A soft contact footprint under the projecting case and pedal board.
  // It is fixed to the floor, independent of the view and playing time.
  const shade=document.createElement("canvas");
  shade.width=512;shade.height=128;
  const pen=shade.getContext("2d")!;
  pen.filter="blur(12px)";pen.fillStyle="#01040ce0";
  pen.fillRect(45,30,422,55);pen.fillRect(218,74,76,22);
  const shadeMap=new T.CanvasTexture(shade);
  const under=new T.MeshBasicMaterial({map:shadeMap,transparent:true,depthWrite:false});
  part(new T.PlaneGeometry(10.7,5).rotateX(-Math.PI/2),under,0,.002,.25);
  for(const [surface,geometries] of batch){
    const mesh=new T.Mesh(mergeGeometries(geometries),surface);
    mesh.receiveShadow=surface!==stained;
    group.add(mesh);
  }
}
