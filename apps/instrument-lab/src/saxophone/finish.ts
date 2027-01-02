import * as T from "three";
import {tau} from "./card";

// Linear-radiance panorama. Long luminous strips on the atelier walls
// produce continuous highlights even when the narrow rods turn edge on.
export function atelier(){
  const w=768,h=384,pixels=new Uint16Array(w*h*4);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const a=tau*(i/w-.5),b=Math.PI*(j/h-.5),c=Math.cos(b);
    const panel=(x:number,y:number,l:number,r:number)=>
      Math.abs(a-x)<l&&Math.abs(b-y)<r?Math.min(1,(r-Math.abs(b-y))*55,(l-Math.abs(a-x))*90):0;
    const soft=6*panel(-2.38,.52,.32,.59)+12*panel(.22,.32,.061,.87)
      +4.9*panel(1.26,.56,.40,.39)+2.5*panel(-.4,1.4,3.6,.24)
      +6*panel(2.44,-.3,.037,.54)+1.9*panel(.82,-.69,.42,.018);
    const sky=3.8*panel(-1.2,.03,.29,.65)+9*panel(2.74,.38,.17,.49)
      +.26*Math.max(0,Math.sin(5*a)*c)**3;
    const oak=3.2*panel(.5,-.66,.71,.1)+7*panel(-2.95,-.04,.04,.55)
      +.75*Math.max(0,-Math.sin(6*a)*c)**6+.44*panel(-1.32,-.95,1.2,.3);
    const g=.033+.048*(.5+.5*Math.sin(4*a+1.3*b))*c;
    const k=4*(j*w+i);
    pixels[k]=T.DataUtils.toHalfFloat(g+.58*sky+1.02*soft+oak);
    pixels[k+1]=T.DataUtils.toHalfFloat(g+.79*sky+soft+.64*oak);
    pixels[k+2]=T.DataUtils.toHalfFloat(g+1.25*sky+.95*soft+.36*oak);
    pixels[k+3]=15360;
  }
  const t=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.HalfFloatType);
  t.mapping=T.EquirectangularReflectionMapping;
  t.colorSpace=T.LinearSRGBColorSpace;t.needsUpdate=true;
  return t;
}

function texture(width:number,height:number,draw:(c:CanvasRenderingContext2D)=>void){
  const surface=document.createElement("canvas");
  surface.width=width;surface.height=height;
  draw(surface.getContext("2d")!);
  const map=new T.CanvasTexture(surface);map.colorSpace=T.SRGBColorSpace;map.anisotropy=8;
  return map;
}

export function nameplate(){
  const map=texture(1024,448,c=>{
    c.fillStyle="#100f0d";c.fillRect(0,0,1024,448);
    c.strokeStyle=c.fillStyle="#ffe8a4";
    c.textAlign="center";c.lineWidth=5;
    c.beginPath();c.roundRect(9,9,1006,430,94);c.stroke();
    c.lineWidth=2;
    c.beginPath();c.roundRect(24,24,976,400,81);c.stroke();
    c.font="italic 156px Georgia,serif";c.fillText("FrankenSim",510,262,868);
    c.font="36px Georgia,serif";c.fillText("S  O  P  R  A  N  O     ·     B ♭",512,347);
    for(const flip of [1,-1]){
      c.save();c.translate(512,110);c.scale(flip,1);
      c.beginPath();c.moveTo(0,-40);c.lineTo(19,0);c.lineTo(0,25);
      c.bezierCurveTo(50,-45,75,-47,105,-22);
      c.bezierCurveTo(135,6,64,11,86,-22);c.stroke();
      c.beginPath();c.moveTo(30,7);c.quadraticCurveTo(74,-9,296,-5);
      c.quadraticCurveTo(60,0,30,7);c.fill();c.restore();
    }
  });
  return new T.MeshStandardMaterial({map,roughness:.32,metalness:.58});
}

export function pearl(){
  const map=texture(192,192,c=>{
    const d=c.createImageData(192,192);
    for(let y=0;y<192;y++)for(let x=0;x<192;x++){
      const w=.5+.5*Math.sin(.084*y+Math.sin(.12*x)+2*Math.cos(.056*(x+y))+.8*Math.sin(.24*x-.2*y));
      const i=4*(y*192+x);
      d.data.set([206+w*47,219+w*30,214+(1-w)*32,255],i);
    }
    c.putImageData(d,0,0);
  });
  return new T.MeshPhysicalMaterial({color:0xfff9ec,map,metalness:.1,roughness:.27,clearcoat:.74,
    clearcoatRoughness:.25,iridescence:.22,iridescenceIOR:1.45});
}
