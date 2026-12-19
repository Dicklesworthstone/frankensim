import {clamp,blue,gold,mint,milk,muted,paper,trace} from "./observatory.ts";
import type {Recording} from "./studyArchive.ts";

type Pen=ReturnType<typeof paper>;
// 42.7 ms Hann analysis, bin-centred sinusoid amplitude in Pa. No FFT
// result participates in audio playback, actuation or probe generation.
const N=2048;
const cos=Float64Array.from({length:N},(_,i)=>Math.cos(-2*Math.PI*i/N));
const sin=cos.map((_,i)=>Math.sin(-2*Math.PI*i/N));
const reverse=new Uint16Array(N);
for(let i=1;i<N;i++)reverse[i]=(reverse[i>>1]!>>1)|((i&1)*(N>>1));
// Synchronous scratch space. Each column consumes its magnitudes before
// the next transform. No frame allocations for the three FFT vectors.
const re=new Float64Array(N),im=new Float64Array(N),mag=new Float32Array(N/2);
function transform(a:Recording,index:number,side:number){
  im.fill(0);
  for(let i=0;i<N;i++)re[reverse[i]!]=.5*(1-cos[i]!)*a.pressure(index+i-N/2,side);
  for(let step=2;step<=N;step*=2) for(let i=0;i<N;i+=step){
    for(let k=0;k<step/2;k++){
      const u=i+k,v=u+step/2,j=k*N/step;
      const x=re[v]!*cos[j]!-im[v]!*sin[j]!,y=re[v]!*sin[j]!+im[v]!*cos[j]!;
      re[v]=re[u]!-x;im[v]=im[u]!-y;
      re[u]=re[u]!+x;im[u]=im[u]!+y;
    }
  }
  for(let j=0;j<=513;j++)mag[j]=4*Math.sqrt(re[j]!**2+im[j]!**2)/N;
  return mag;
}
const ampDb=(v:number)=>20*Math.log10(Math.max(v,1e-6));
const logHz=(part:number)=>400*30**part;
const stops=[[6,17,28],[21,51,81],[37,103,150],[43,191,173],[248,185,91],[255,247,211]];
// Pack through the same native byte order as the waterfall pixels.
const scale=new Uint32Array(256);
const colors=new Uint8ClampedArray(scale.buffer);
for(let i=0;i<scale.length;i++){
  const u=i/255*4.99999,k=Math.floor(u);
  colors.set(stops[k]!.map((v,j)=>Math.round(v+(u-k)*(stops[k+1]![j]!-v))),4*i);
  colors[4*i+3]=255;
}
export function waterfall(a:Recording){
  const cached=new Map<number,Uint32Array>();
  const tape=document.createElement("canvas");
  const nx=277,ny=196;
  tape.width=nx;tape.height=ny;
  const g=tape.getContext("2d")!,data=g.createImageData(nx,ny);
  const pixels=new Uint32Array(data.data.buffer),blank=new Uint32Array(ny);
  const shown=new Array<Uint32Array|undefined>(nx);
  let center=NaN,mic=NaN;
  tape.addEventListener?.("contextrestored",()=>{center=NaN});
  const bins=Float64Array.from({length:ny},(_,j)=>logHz(1-j/(ny-1))*N/48000);
  const complete=(sample:number,side:number)=>a.hasAudio(Math.floor((sample-N/2)/48000),side<0?-1:side+1)
    &&a.hasAudio(Math.floor((sample+N/2-1)/48000),side<0?-1:side+1);
  function column(i:number,side:number){
    const key=i*6+side;
    const old=cached.get(key);
    if(old)return old;
    // Do not cache a zero or NaN column while a neighbour is in flight.
    if(!complete(i*240,side))return blank;
    const f=transform(a,i*240,side);
    const rgba=new Uint32Array(ny);
    for(let j=0;j<ny;j++){
      const t=bins[j]!,k=Math.floor(t);
      const db=ampDb((k+1-t)*f[k]!+(t-k)*f[k+1]!);
      const color=scale[Math.round(clamp((db+75)/75)*255)];
      if(color===undefined)throw new TypeError("Invalid spectrum level");
      rgba[j]=color;
    }
    cached.set(key,rgba);
    if(cached.size>900)cached.delete(cached.keys().next().value!);
    return rgba;
  }
  return (p:Pen,sample:number,side:number,pick:number,partials=false)=>{
    const {c,w,h,label,line}=p;
    const x=43,y=28,width=w-x-8,height=h-y-25;
    const j=Math.round(sample/240);
    const shift=side===mic?j-center:NaN;
    center=NaN; // A failed column or upload forces a full refresh on retry.
    if(!(Math.abs(shift)<nx))shown.fill(undefined);
    else if(shift!==0){
      // Move all rows at once. Invalidate the exposed edge in every row
      // so even blank columns replace pixels carried across row boundaries.
      const dst=Math.max(0,-shift),src=Math.max(0,shift);
      pixels.copyWithin(dst,src);
      shown.copyWithin(dst,src);
      if(shift>0)shown.fill(undefined,nx-shift);
      else shown.fill(undefined,0,-shift);
    }
    let dirty=shift!==0;
    for(let i=0;i<nx;i++){
      const n=j+i-138;
      const col=column(n,side);
      // Always query the cache. A missing page can arrive while paused.
      if(col===shown[i])continue;
      shown[i]=col;
      dirty=true;
      for(let k=0;k<ny;k++)pixels[nx*k+i]=col[k]!;
    }
    if(dirty)g.putImageData(data,0,0);
    center=j;mic=side;
    c.drawImage(tape,x,y,width,height);
    const row=(hz:number)=>y+height*(1-Math.log(hz/400)/Math.log(30));
    for(const hz of [500,1000,2000,4000,8000,12000]){
      line(x,row(hz),x+width,row(hz));
      label(hz>=1000?hz/1000+"k":""+hz,x-6,row(hz),muted,"right");
    }
    if(!complete(sample,side))return;
    const f=transform(a,sample,side);
    let peak=17;
    for(let i=18;i<=512;i++)if(f[i]!>f[peak]!)peak=i;
    const idx=pick>=0?Math.round(logHz(1-pick)*N/48000):peak;
    const hz=idx*48000/N;
    line(x+width/2,y,x+width/2,y+height,milk+"bb");
    if(pick<0&&ampDb(f[peak]!)< -75){
      label("Below display range",x,11,muted);
      return;
    }
    if(partials)for(let n=2;n*hz<=12000&&n<=8;n++){
      const y=row(n*hz);
      line(x,y,x+width,y,mint+"9e");
      label(n+"×",x+width-3,y-5,milk,"right",9);
    }
    line(x,row(hz),x+width,row(hz),gold);
    p.dot(x+width/2,row(hz),3,milk);
    label((pick>=0?"Probe ":"Peak ")+Math.round(hz)+" Hz",x,11,milk);
    label(ampDb(f[idx]!).toFixed(1)+" dB re 1 Pa",x+width,11,gold,"right");
    label("−690 ms",x,h-10);label("Now",x+width/2,h-10,milk,"center");label("+690 ms",x+width,h-10,muted,"right");
  };
}
export function fingers(p:Pen,a:Recording,k:number){
  const {w,h,label,c,line}=p;
  const left=38,width=w-left-9;
  const step=(h-38)/6;
  for(let j=0;j<6;j++){
    const y=15+(j+.5)*step;
    label((j<3?"L":"R")+(1+j%3),5,y,j<3?gold:mint,"left",12);
    for(let i=0;i<301;i++){
      const b=k-150+i;
      if(b<0||b>=a.n)continue;
      const coverage=1-a.summary[b*8+6-j]!;
      c.fillStyle=(j<3?gold:mint)+(coverage<.001?"12":"84");
      c.fillRect(left+width*i/301,y-step*.34,width/301+.5,step*.68);
      if(coverage>.001){
        c.fillStyle=j<3?gold:mint;
        c.fillRect(left+width*i/301,y+step*(.34-.68*coverage),width/301+.5,step*.68*coverage);
      }
    }
  }
  for(const n of a.notes){
    const x=(tick:number)=>left+width*(.5+(tick-k)/300);
    if(Math.abs(n.start-k)<=150)line(x(n.start),15,x(n.start),h-25,"#10252cb5");
    const beat=n.downbeat??n.start;
    if((n.beat===0||n.downbeat!==undefined)&&Math.abs(beat-k)<=150)
      label(n.bar?"Bar "+n.bar:"Call",x(beat),7,milk);
  }
  const now=left+width/2;
  line(now,12,now,h-19,"#051014",3);line(now,12,now,h-19,milk,1.4);
  label("−400 ms",left,h-9);label("Shut = bright",now,h-9,milk,"center");label("+400 ms",w-8,h-9,muted,"right");
}
export function shape(p:Pen,a:Recording,k:number,frame:number,probe:number){
  const {c,w,h,label,line,dot}=p;
  const span=w-26,mid=h*.52;
  const row=a.sample(frame);
  const x=(i:number)=>12+span*i/110;
  const y=(v:number)=>mid-v*(h-62)/2000;
  for(let j=0;j<6;j++){
    const i=a.g[28+4*j]!/a.g[8]!*110;
    line(x(i),31,x(i),h-25);
    label(String(6-j),x(i),h-13,row&&row[152+j]!>.5?mint:muted,"center");
  }
  line(12,mid,w-14,mid);
  for(const sign of [-1,1]){
    trace(p,111,i=>[x(i),y(sign*a.rms(k,i))],blue+"bb",1.5);
    c.lineTo(x(110),mid);c.lineTo(x(0),mid);
    c.fillStyle=blue+"19";c.fill();
  }
  if(row){
    trace(p,111,i=>[x(i),y(row[i+16]!)],gold,2);
    dot(x(probe),y(row[16+probe]!),3,milk);
    line(x(probe),30,x(probe),h-28,milk+"99");
    label((a.g[8]!*1000*probe/110).toFixed(1)+" mm   "+row[16+probe]!.toFixed(1)+" Pa",12,13,milk);
  }
  label("±1 kPa",w-12,13,muted,"right");
  label("Window",12,h-13);label("Foot",w-14,h-13,muted,"right");
}
export function orbit(p:Pen,a:Recording,frame:number,j?:number){
  const {label,line,dot,w,h}=p;
  const cx=w*.54,cy=h*.50;
  const x=(q:number)=>cx+(w-75)*q/.00052;
  const y=(mm:number)=>cy-(h-60)*mm/6;
  line(36,cy,w-11,cy);
  line(cx,26,cx,h-26);
  const edge=a.g[26]!*1000;
  line(36,y(edge),w-11,y(edge),gold+"9c");
  label("Edge",1,y(edge),gold);
  const get=(i:number)=>j===undefined?a.sample(frame-i):a.instant(j-i);
  const n=j===undefined?72:144;
  for(let i=0;i<n;i++){
    const u=get(i),v=get(i+1);
    if(!u||!v)continue;
    p.c.globalAlpha=1-i/(n+1);
    line(x(u[6]!),y(u[7]!*1000),x(v[6]!),y(v[7]!*1000),mint,1.65);
  }
  p.c.globalAlpha=1;
  const now=get(0);
  if(now)dot(x(now[6]!),y(now[7]!*1000),3.5,milk);
  label("Jet deflection  ±3 mm",4,12,milk);label(j===undefined?"Last 12 ms":"Last 3 ms",w-5,12,muted,"right");
  label("Window flow  ±260 mL/s",cx,h-10,muted,"center");
}
