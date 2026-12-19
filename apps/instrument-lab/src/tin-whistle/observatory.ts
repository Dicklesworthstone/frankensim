import type {Recording} from "./studyArchive.ts";

export const gold="#ffc578",mint="#77e5cd",blue="#8acbff",rose="#ff9a79",milk="#fffae7",muted="#a6c3c5";
export function paper(canvas:HTMLCanvasElement){
  const c=canvas.getContext("2d")!,d=Math.min(2,devicePixelRatio);
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d); canvas.height=Math.round(h*d);
  }
  c.setTransform(d,0,0,d,0,0);
  c.clearRect(0,0,w,h);
  c.lineWidth=1;
  c.lineJoin="round";
  c.lineCap="round";
  function label(s:string,x:number,y:number,color=muted,align:CanvasTextAlign="left",size=10){
    c.fillStyle=color;c.textAlign=align;c.textBaseline="middle";
    c.font=size+"px 'JetBrains Mono',monospace";c.fillText(s,x,y);
  }
  function line(x:number,y:number,u:number,v:number,color="#e4ffff22",width=1){
    c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
  }
  function dot(x:number,y:number,r:number,color=milk){
    c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill();
  }
  return {c,w,h,line,dot,label};
}
type Pen=ReturnType<typeof paper>;
export function trace(p:Pen,n:number,point:(i:number)=>number[],color:string,width=1.5){
  const {c}=p;
  c.beginPath();
  let start=true;
  for(let j=0;j<n;j++){
    const [x,y]=point(j);
    if(!Number.isFinite(x)||!Number.isFinite(y)){start=true;continue;}
    if(start)c.moveTo(x!,y!); else c.lineTo(x!,y!);
    start=false;
  }
  c.strokeStyle=color;c.lineWidth=width;c.stroke();
}
export const clamp=(v:number,low=0,high=1)=>Math.max(low,Math.min(high,v));

// Period from the microphone only. Refuse to attach a note name to a
// transient. The first good peak keeps an octave jump visible.
export function pitch(a:Float32Array,i:number){
  const start=Math.max(0,i-432),end=Math.min(a.length-112,i+432);
  if(end-start<250)return 0;
  let energy=0;
  for(let j=start;j<end;j++)energy+=a[j]!**2;
  if(energy<(end-start)*1.e-6)return 0;
  function corr(d:number){
    let cross=0,e=0;
    for(let j=start;j<end;j++){cross+=a[j]!*a[j+d]!;e+=a[j+d]!**2;}
    return cross/Math.sqrt(energy*e);
  }
  let l=corr(12),m=corr(13);
  for(let k=13;k<110;k++){
    const r=corr(k+1);
    if(m>.80&&m>l&&m>=r)return 48000/(k+.5*(l-r)/(l+r-2*m));
    l=m;m=r;
  }
  return 0;
}

export function scope(canvas:HTMLCanvasElement,data:number[],color:string,limit:number){
  const p=paper(canvas),{w,h,c,line,dot}=p;
  for(let i=1;i<12;i++)line(i*w/12,2,i*w/12,h-2,i===6?"#eaffff66":"#eaffff10");
  line(0,h/2,w,h/2);
  const y=(v:number)=>h*(.5-.45*v/limit);
  c.shadowColor=color+"88";c.shadowBlur=5;
  trace(p,data.length,i=>[i*w/(data.length-1),y(data[i]!)],color,1.35);
  c.shadowBlur=0;
  if(Number.isFinite(data[(data.length-1)/2]))dot(w/2,y(data[(data.length-1)/2]!),2.7);
}

export function energyPlot(p:Pen,a:Recording,k:number){
  const {w,h,line,c,label}=p;
  const names=["Bore","Edge","Vortex","Turbulence","Radiation","Viscosity"];
  const dx=w<420?82:104,dy=(h-51)/6,mid=(w+dx-65)/2;
  const vals=Array.from({length:6},(_,j)=>{
    let sum=0;
    const lo=Math.max(0,k-4),hi=Math.min(a.n,k+5);
    for(let i=lo;i<hi;i++)sum+=a.watts[6*i+j]!;
    return 1000*sum/(hi-lo);
  });
  const max=Math.max(1,...vals.map(Math.abs));
  const half=mid-dx;
  line(mid,23,mid,h-22,"#fff7");
  label("OUT",dx,12,rose);label("IN",mid+half,12,mint,"right");
  vals.forEach((v,j)=>{
    const y=26+(j+.5)*dy;
    const color=v>0?mint:rose;
    line(dx,y,mid+half,y);
    c.fillStyle=color;c.fillRect(mid,y-dy*.18,v*half/max,dy*.36);
    label(names[j]!,0,y,milk,"left",w<420?10:12);
    label((v>0?"+":"")+v.toFixed(3),w-2,y,color,"right",11);
  });
  label("Window plug  ·  mW  ·  ±"+max.toFixed(2),mid,h-9,muted,"center");
}
export function directivity(p:Pen,a:Recording,k:number,side:number){
  const {w,h,c,line,label,dot}=p;
  const r=Math.min(.39*h,.34*w),x=w*.5,y=h*.5;
  const lo=Math.max(0,k-4),hi=Math.min(k+5,a.n);
  if(!a.hasRays(Math.floor(lo/375))||!a.hasRays(Math.floor((hi-1)/375))){
    label("Waiting for the full 24 ms window",x,y,muted,"center");
    return;
  }
  const values=Array.from({length:17},(_,j)=>{
    let sum=0;
    for(let t=lo;t<hi;t++)sum+=a.polar(t,j)**2;
    return Math.sqrt(sum/(hi-lo));
  });
  const top=Math.max(.005,...values);
  for(let j=1;j<=4;j++){
    c.strokeStyle="#d0fff129";c.lineWidth=1;c.beginPath();c.arc(x,y,r*j/4,0,2*Math.PI);c.stroke();
  }
  line(x-r,y,x+r,y);
  for(let j=0;j<17;j++){
    const u=j/8-1,v=Math.sqrt(1-u*u);
    line(x+r*u,y-r*v,x-r*u,y+r*v,"#94d6ff16");
  }
  const surface=(i:number)=>{
    const j=i>16?32-i:i,u=j/8-1;
    const amp=r*values[j]!/top;
    return [x+amp*u,y+(i>16?1:-1)*amp*Math.sqrt(1-u*u)] as const;
  };
  const grad=c.createLinearGradient(x-r,0,x+r,0);grad.addColorStop(0,"#ffb16255");grad.addColorStop(1,"#41d9cd45");
  trace(p,33,i=>[...surface(i)],mint,1.8);c.fillStyle=grad;c.fill();
  for(let j=0;j<17;j++){const [u,v]=surface(j);dot(u,v,2.8,gold);}
  line(x-11,y,x+28,y,milk,3);dot(x-11,y,4,mint);
  label("Head",x-r-8,y,gold,"right");label("Foot",x+r+8,y,mint);
  label("1 m  ·  outer ring "+(top*1000).toFixed(1)+" mPa",x,11,milk,"center");
  if(side>=2){
    const j=2+6*(side-2),u=j/8-1;
    line(x,y,x+u*r,y-r*Math.sqrt(1-u*u),milk,1.6);
    dot(...surface(j),4,milk);
    label("Selected · "+(1000*values[j]!).toFixed(2)+" mPa RMS",x,h-10,mint,"center");
  }else label("Mirror about bore axis",x,h-10,muted,"center");
}
const measured=new WeakMap<Recording,number[][]>();
export function climbPlot(p:Pen,a:Recording,k:number){
  const {w,h,line,label,dot}=p;
  let history=measured.get(a);
  if(!history){
    history=[];
    for(let i=150;i<2800;i+=5)history.push([a.summary[8*i]!,pitch(a.mic,128*i),i]);
    measured.set(a,history);
  }
  const x=(v:number)=>39+(w-70)*(v-120)/960;
  const y=(hz:number)=>h-25-(h-57)*(hz-650)/1200;
  for(const v of [800,1000,1200,1400,1600,1800]){
    line(38,y(v),w-29,y(v));label(String(v),32,y(v),muted,"right");
  }
  for(const v of [200,400,600,800,1000]){
    line(x(v),25,x(v),h-25);label(String(v),x(v),h-12,muted,"center");
  }
  label("Hz",4,10);label("Pa",w-1,h-12,muted,"right");
  label("Rising →",w*.3,10,gold,"center",12);label("← Falling",w*.72,10,mint,"center",12);
  for(const [v,f,t] of history){
    if(f!>650&&f!<1850)dot(x(v!),y(f!),1.85,t!<1440?gold:mint);
  }
  const v=a.summary[k*8]!,f=pitch(a.mic,k*128);
  if(v>=120)line(x(v),25,x(v),h-25,milk);
  if(v>=120&&f>650&&f<1850){dot(x(v),y(f),7,milk);dot(x(v),y(f),4,"#152328");}
}
