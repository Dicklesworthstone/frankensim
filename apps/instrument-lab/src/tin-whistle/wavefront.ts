import type {Recording} from "./studyArchive.ts";
import {gold,mint,milk} from "./observatory.ts";

// Continuation of the measured surface into ideal free air. At radius r,
// use p(1 m, t - (r-1)/c) / r. Interpolate linearly in direction cosine
// and time. All values inside the surface are deliberately left blank.
const speed=Math.sqrt(141855/1.204);
export function coordinates(x:number,y:number){
  const r=Math.hypot(x,y);
  if(r<1)return;
  const d=(r-1)*6000/speed;
  const f=8*(1+x/r);
  const j=Math.min(15,Math.floor(f));
  return {r,j,u:f-j,i:Math.floor(d),v:d-Math.floor(d)};
}
function projection(width:number,height:number){
  const image=document.createElement("canvas");
  image.width=width;image.height=height;
  const g=image.getContext("2d")!,pixels=g.createImageData(width,height);
  const n=width*height,idx=new Int32Array(n).fill(-1);
  const u=new Float32Array(n),v=new Float32Array(n),dist=new Float32Array(n);
  const size=Math.min(height*.30,width*.35);
  let history=0;
  for(let y=0;y<=height/2;y++){
    const row=y*width,dy=(y-height/2)/size;
    for(let x=0;x<width;x++){
      const k=row+x,p=coordinates((x-width/2)/size,dy);
      if(!p)continue;
      idx[k]=p.i*17+p.j;u[k]=p.u;v[k]=p.v;dist[k]=1/p.r;
      history=Math.max(history,p.i+2);
    }
    // Only radius depends on dy. Its opposite lies at height-y, leaving row 0 unpaired.
    const opposite=height-y;
    if(opposite<height&&opposite>y){
      const target=opposite*width,end=row+width;
      idx.copyWithin(target,row,end);
      u.copyWithin(target,row,end);
      v.copyWithin(target,row,end);
      dist.copyWithin(target,row,end);
    }
  }
  const m=new Float32Array(history*17);
  function draw(a:Recording,t:number){
    for(let j=0;j<m.length;j++)m[j]=a.ray(t-Math.floor(j/17),j%17);
    const c=pixels.data;
    for(let k=0;k<n;k++){
      const i=idx[k]!;
      if(i<0)continue;
      const h=u[k]!,q=v[k]!;
      const p=((1-h)*m[i]!+h*m[i+1]!)*(1-q)+((1-h)*m[i+17]!+h*m[i+18]!)*q;
      const z=Math.sqrt(Math.min(1,Math.abs(p)*dist[k]!/.4));
      c[4*k]=7+z*(p>0?248:87);
      c[4*k+1]=21+z*(p>0?165:174);
      c[4*k+2]=32+z*(p>0?60:223);
      c[4*k+3]=Number.isFinite(p)?245:0;
    }
    g.putImageData(pixels,0,0);
    return image;
  }
  return {width,height,draw};
}
let grid:ReturnType<typeof projection>|undefined;
export function wavefront(c:CanvasRenderingContext2D,a:Recording,t:number,w:number,h:number,guide:boolean,waves=true,ear=0){
  if(!(w>0&&h>0))return;
  const scale=Math.min(1,640/w,420/h),width=Math.max(1,Math.round(w*scale)),height=Math.max(1,Math.round(h*scale));
  if(!grid||grid.width!==width||grid.height!==height)grid=projection(width,height);
  if(waves)c.drawImage(grid.draw(a,t),0,0,w,h);
  if(!guide)return;
  const r=Math.min(h*.30,w*.35);
  c.lineWidth=1;c.font="11px 'JetBrains Mono', monospace";
  c.textAlign="center";c.textBaseline="middle";
  for(let i=1;i*r<Math.hypot(w,h)*.5;i++){
    c.strokeStyle=i===1?mint:"#fffae75c";
    c.beginPath();c.arc(w/2,h/2,r*i,0,Math.PI*2);c.stroke();
    if(i*r+41<w*.5){
      const x=w/2-r*i-24;
      c.fillStyle="#06161edd";c.fillRect(x-17,h/2-10,34,20);
      c.fillStyle=milk;c.fillText(i+" m",x,h/2);
    }
  }
  c.fillStyle=mint;c.fillText("17 rays",w/2,h/2-r*.49);
  c.fillStyle=gold;c.fillText("Enlarged",w/2,h/2+r*.62);
  for(let j=0;j<=16;j++){
    const angle=Math.acos(j/8-1);
    const active=ear>=3&&j===2+6*(ear-3);
    c.fillStyle=active?milk:gold;
    c.beginPath();c.arc(w/2+Math.cos(angle)*r,h/2-Math.sin(angle)*r,active?6:2.7,0,2*Math.PI);
    c.fill();
  }
}
