import { magnitude, RATE, START, KEYS, FLOW, CHIMNEY, MOUTH, CONTACT, LIP, AIRWAY, THROAT, AXIAL, STATIONS, NODES, type Geometry } from "./engine";
import { binHz, fingers, mapHeight, mapWidth, vent, type Lab, type Data } from "./toscaPhysics";

const gold="#ffc879",mint="#81e2d6",rose="#ff9485",paper="#f6e4cc";
const get=(id:string)=>document.getElementById(id)!;
export const clamp=(v:number,a:number,b:number)=>Math.max(a,Math.min(b,v));
export function plot(id:string) {
  const canvas=get(id) as HTMLCanvasElement, g=canvas.getContext("2d")!;
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio);
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  g.setTransform(d,0,0,d,0,0);
  g.clearRect(0,0,w,h);g.lineWidth=1;g.font="11px Jet, monospace";g.textAlign="left";
  return {w,h,g};
}
export interface Frame {
  from:number; f:number; row:Float32Array; fields:Float32Array[]; sweep:Float32Array; action:Float32Array;
  signal:Float32Array; profile:Geometry; take:Data; view:string; hole:number; station:number;
  moment:number; sample:number; start:number; interval:number;
}
export type Point={x:number;y:number};

// Estimate a period in the inlet, without consulting the fingering or the
// part. A weak or noisy attack gets a dash. 32 ms at 6 kHz gives at least
// four cycles at the bottom of the sealed experiment.
export function pitch({f,from,sweep,action}:Frame) {
  const i=Math.floor((f-from)/8);
  if(i<192)return 0;
  const p=Float64Array.from({length:192},(_,k)=>{
    const j=i-191+k;
    return action[5*j]!-sweep[3*j]!;
  });
  const avg=p.reduce((s,v)=>s+v,0)/p.length;
  for(let k=0;k<p.length;k++)p[k]=p[k]!-avg;
  const energy=p.reduce((s,v)=>s+v*v,0);
  if(energy<p.length*50**2)return 0;
  function correlation(j:number){
    let aa=0,bb=0,ab=0;
    for(let k=j;k<p.length;k++){
      const a=p[k]!,b=p[k-j]!;
      aa+=a*a;bb+=b*b;ab+=a*b;
    }
    return ab/Math.sqrt(aa*bb);
  }
  // Only the first peak and its two neighbors enter the period estimate.
  let prev=correlation(4),peak=correlation(5);
  for(let j=5;j<51;j++){
    const next=correlation(j+1);
    if(!(peak>.84 && peak>prev && peak>=next)){
      prev=peak;peak=next;
      continue;
    }
    const period=j+.5*(next-prev)/(2*peak-prev-next);
    // Two modes can nearly repeat together at a pitch neither carries.
    // Require 5% of the inlet mean square in the candidate fundamental
    // (Hann coherent gain 1/2). This guards the label only.
    // On high notes the recurrence may span only seven samples. The
    // shape of that peak depends on the harmonics, biasing a parabolic
    // fit. Measure the fundamental's residual phase advance instead.
    // Demodulate both windows against the same absolute sample clock.
    let re=0,im=0,r0=0,i0=0,r1=0,i1=0;
    for(let k=0;k<p.length;k++){
      const a=2*Math.PI*k/period;
      const x=p[k]!*Math.cos(a),y=-p[k]!*Math.sin(a);
      const w=1-Math.cos(2*Math.PI*k/p.length);
      re+=w*x;im+=w*y;
      if(k<128){
        const left=1-Math.cos(2*Math.PI*k/127);
        r0+=left*x;i0+=left*y;
      }
      if(k>=64){
        const right=1-Math.cos(2*Math.PI*(k-64)/127);
        r1+=right*x;i1+=right*y;
      }
    }
    if(2*(re*re+im*im)<.05*p.length*energy)return 0;
    const hz=6000/period;
    // Retain the longer estimate below five cycles per short window.
    if(128/period<5)return hz;
    const drift=Math.atan2(i1*r0-r1*i0,r1*r0+i1*i0);
    return hz+drift*6000/(64*2*Math.PI);
  }
  return 0;
}

function gauge(i:number,label:string,value:string,reference:string){
  get("label"+i).textContent=label;get("value"+i).textContent=value;
  const c=plot("sensor"+i),{g,w,h}=c;
  g.strokeStyle="#ffffff14";g.lineWidth=1;g.beginPath();
  for(let j=0;j<=8;j++){g.moveTo(w*j/8,0);g.lineTo(w*j/8,h-14);}
  for(let j=0;j<3;j++){g.moveTo(0,(h-14)*j/2);g.lineTo(w,(h-14)*j/2);}
  g.stroke();
  g.fillStyle="#b7aaab";g.font="10px Jet, monospace";g.fillText(reference,1,h-2,w-2);
  return c;
}

// Mark physical zero even for asymmetric ranges (compression and reverse flow).
function zero(c:ReturnType<typeof plot>,fraction:number,vertical=false){
  const {g,w,h}=c;
  g.fillStyle="#fff5dc55";
  if(vertical)g.fillRect(3+fraction*(w-6),3,1,h-20);
  else g.fillRect(3,3+(1-fraction)*(h-20),w-6,1);
  return c;
}

function line(c:ReturnType<typeof plot>, n:number, colour:string, y:(i:number)=>number,
              x=(i:number)=>i/(n-1)){
  const {g,w,h}=c;
  g.lineWidth=1.55;g.strokeStyle=colour;g.beginPath();
  for(let i=0;i<n;i++)g.lineTo(clamp(x(i),0,1)*(w-6)+3,3+(h-20)*(1-clamp(y(i),0,1)));
  g.stroke();g.fillStyle=colour;
  g.beginPath();g.arc(3+clamp(x(n-1),0,1)*(w-6),3+(h-20)*(1-clamp(y(n-1),0,1)),2.6,0,2*Math.PI);g.fill();
}

// Pressure is sampled at nodes. Volume flow is sampled on every eighth
// edge. Give the distance to the actual flow probe, even at the ends.
function boreLoop(b:Frame,count:number) {
  const edge=clamp(Math.round((b.station-4.5)/8),0,STATIONS-1);
  const mm=Math.round(1000*b.profile.length*(8*edge+4.5)/(NODES-1));
  const first=b.start+Math.floor(b.sample/count)*count;
  const flow=(r:Float32Array)=>1e6*r[AXIAL+edge]!;
  const c=gauge(2,"Flow at "+mm+" mm",Math.round(flow(b.row))+" mL/s","Tap ±3 kPa →    Flow ±1.6 L/s ↑");
  zero(c,.5);zero(c,.5,true);
  const {g,w,h}=c;
  const x=(r:Float32Array)=>3+(w-6)*clamp(.5+r[START+b.station]!/6000,0,1);
  const y=(r:Float32Array)=>3+(h-20)*clamp(.5-flow(r)/3200,0,1);
  g.strokeStyle=mint;g.lineWidth=1.3;g.beginPath();
  for(let j=0;j<count;j++){
    const r=b.fields[first+j]!;
    g.lineTo(x(r),y(r));
  }
  g.stroke();
  g.fillStyle=gold;g.beginPath();g.arc(x(b.row),y(b.row),3.5,0,Math.PI*2);g.fill();
}

export function gauges(b:Frame,windowSamples=0){
  const {row,signal,view,f,action,sweep,station,hole,fields,profile}=b;
  const last=Math.floor((f-b.from)/8);
  const k=(i:number)=>Math.max(0,last-95+i);
  const tick=Math.floor(f/b.interval);
  const past=(i:number,j:number)=>i===119?row[j]!:fields[Math.max(0,tick-119+i)]![j]!;
  const num=(x:number,d=0)=>(Math.abs(x)<.5*10**(-d)?0:x).toFixed(d);
  const inlet=()=>line(gauge(1,"Bore entrance",num(row[1]!)+" Pa","±3 kPa  ·  last 16 ms"),96,mint,
    i=>.5+(action[k(i)*5]!-sweep[k(i)*3]!)/6000);
  const sound=()=>{
    const n=1152;
    const p=(i:number)=>signal[Math.max(0,f-b.from-n+1+i)]!;
    let power=0;
    for(let i=0;i<n;i++)power+=p(i)**2;
    line(gauge(2,"Listener",num(Math.sqrt(power/n)*1000)+" mPa RMS","±3.2 Pa  ·  left / mono  ·  24 ms"),
      n,rose,i=>.5+p(i)/6.4);
  };
  if(view==="work"){
    const j=(i:number)=>Math.max(0,last-143+i);
    const tip=(i:number)=>sweep[3*j(i)+2]!;
    const tongue=(i:number)=>-action[5*j(i)+3]!*1000;
    const p=(i:number)=>action[5*j(i)]!-sweep[3*j(i)]!;
    line(gauge(0,"Tongue load",num(tongue(143),2)+" mN","0–200 mN  ·  √ scale  ·  last 24 ms"),
      144,gold,i=>Math.sqrt(Math.max(0,tongue(i))/200));
    line(zero(gauge(1,"Reed tip",num(tip(143)*1e6)+" µm","−10 to 540 µm  ·  last 24 ms"),10/550),144,mint,i=>(tip(i)*1e6+10)/550);
    line(gauge(2,"Bore entrance",num(p(143))+" Pa","±3 kPa  ·  last 24 ms"),144,rose,i=>.5+p(i)/6000);
  }else if(view==="player"){
    line(gauge(0,"Glottal flow",num(row[THROAT+2]!*1e6)+" mL/s","±400 mL/s   ·   2.5 s"),
      120,gold,i=>.5+past(i,THROAT+2)*1250);
    const p=(i:number)=>action[5*k(i)]!;
    const u=(i:number)=>sweep[3*k(i)+1]!+action[5*k(i)+1]!;
    line(zero(gauge(1,"Mouth",num(row[MOUTH]!)+" Pa","−0.1 to 5.5 kPa  ·  last 16 ms"),100/5600),96,mint,i=>(p(i)+100)/5600);
    line(gauge(2,"Into bore",num(row[1]!*(row[4]!+row[5]!)*1000)+" mW","±500 mW  ·  last 16 ms"),
      96,rose,i=>.5+(p(i)-sweep[3*k(i)]!)*u(i));
  }else if(view==="tip"){
    line(zero(gauge(0,"Tip opening",num(row[2]!*1e6)+" µm","−10 to 540 µm  ·  last 16 ms"),10/550),96,gold,i=>(sweep[k(i)*3+2]!*1e6+10)/550);
    const loop=gauge(1,"Jet loop",num(row[4]!*1e6)+" mL/s","−0.2 to 6 kPa →  ·  −50 to 250 mL/s ↑");
    zero(loop,50/300);zero(loop,200/6200,true);
    line(loop,96,mint,i=>(sweep[k(i)*3+1]!*1e6+50)/300,i=>(sweep[k(i)*3]!+200)/6200);
    let total=0;
    for(let j=0;j<34;j++)total+=Math.abs(row[CONTACT+j]!);
    const limit=(b.take.flags>>>30)===1?7:1;
    const c=gauge(2,"Lay reaction",num(total,2)+" N","Tip → heel  ·  √ scale  ·  "+limit+" N per bar");
    for(let j=0;j<34;j++){
      const q=Math.abs(row[CONTACT+j]!);
      c.g.fillStyle=rose;
      c.g.fillRect(j*c.w/34,c.h-15,c.w/34-1,-(c.h-16)*Math.min(1,Math.sqrt(q/limit)));
    }
  }else if(view==="keys"||view==="flow"){
    const h=profile.holes[hole]!;
    line(gauge(0,"Lift · "+(hole+1),num(h.rise*row[KEYS+hole]!*1000,2)+" mm","Closed → full lift  ·  2.5 s"),
      120,gold,i=>past(i,KEYS+hole));
    const count=Array.from(row.subarray(KEYS,KEYS+24)).filter(v=>v>.5).length;
    const c=gauge(1,"Fingering",count+" open","1  Bell end  →  register  24");
    const d=gauge(2,"Port flux",num(row[FLOW+hole]!*1e6)+" mL/s","Out ↑  ·  in ↓  ·  bell at right");
    for(let i=0;i<25;i++){
      if(i<24){
        const step=c.w/24,amount=row[KEYS+i]!;
        c.g.fillStyle=i===hole?"#98623a":"#41383c";c.g.fillRect(i*step+1,1,step-2,c.h-16);
        c.g.fillStyle=i===hole?gold:mint;c.g.fillRect(i*step+1,c.h-15,step-2,-(c.h-16)*amount);
      }
      const step=d.w/25,q=i===24?row[11]!:row[FLOW+i]!;
      d.g.fillStyle=i===hole?paper:q>=0?gold:mint;
      d.g.fillRect(step*i+1,(d.h-14)/2,step-2,-Math.sign(q)*Math.min(1,Math.sqrt(Math.abs(q)/.0016))*(d.h-16)/2);
    }
  }else if(view==="section"){
    const c=gauge(0,"Pressure tap",num(row[START+station]!)+" Pa","±3 kPa  ·  0 to "+num(profile.length*1000)+" mm");
    line(c,153,gold,i=>.5+row[START+i]!/6000);
    c.g.fillStyle=paper;c.g.fillRect(3+station*(c.w-6)/152,0,1,c.h-13);
    if(b.moment>=0){
      const a=gauge(1,"Tap history","Node "+station,"±3 kPa  ·  30 ms");
      line(a,180,mint,i=>.5+fields[b.start+i]![START+station]!/6000);
      a.g.fillStyle=paper;a.g.fillRect(b.sample*a.w/180,0,1,a.h-14);
    }else inlet();
    if(windowSamples)return boreLoop(b,windowSamples);
    const d=gauge(2,"Chimney "+(hole+1),num(row[CHIMNEY+hole]!)+" Pa","±3 kPa  ·  all 24 holes");
    line(d,24,rose,i=>.5+row[CHIMNEY+i]!/6000);
  }else if(view==="body"){
    line(gauge(0,"Breath",num(row[0]!/1000,2)+" kPa","0–4 kPa  ·  last 2.5 s"),120,gold,i=>past(i,0)/4000);
    const loadMax=(b.take.flags>>>30)===1?65:6;
    line(gauge(1,"Lip load",num(row[LIP]!,2)+" N","0–"+loadMax+" N  ·  2.5 s  ·  rest gap "+num(row[LIP+1]!*1e6)+" µm"),
      120,mint,i=>past(i,LIP)/loadMax);
    sound();
  }else{
    const flux=row[11]!*1e6;
    if(view==="wave"){
      const c=gauge(0,"Bell flux",num(flux)+" mL/s","Holes 1–24 + bell  ·  ±1.6 L/s");
      line(c,25,gold,i=>.5+(i===24?row[11]!:row[FLOW+i]!)/.0032);
    }else{
      line(zero(gauge(0,"Valve flow",num(row[4]!*1e6)+" mL/s","−50 to 250 mL/s  ·  last 16 ms"),50/300),96,gold,i=>(sweep[3*k(i)+1]!*1e6+50)/300);
    }
    inlet();sound();
  }
}

const spectrumSize=4096;
let source:Float32Array|undefined;
const columns=new Map<number,Float64Array>();
function spec(b:Frame,frame:number) {
  if(source!==b.signal){columns.clear();source=b.signal;}
  const start=Math.floor((frame-b.from)/240)*240;
  const hit=columns.get(start);
  if(hit)return hit;
  const samples=new Float32Array(spectrumSize);
  samples.set(source.subarray(Math.max(0,start-spectrumSize+1),start+1),Math.max(0,spectrumSize-1-start));
  // Keep the displayed rows at full precision for both colours and cursor.
  const bins=magnitude(samples,true),result=new Float64Array(historyRows);
  for(let y=0;y<historyRows;y++)
    result[y]=20*Math.log10(Math.max(1e-7,bins[historyBins[y]!]!));
  if(columns.size>=400)columns.delete(columns.keys().next().value!);
  columns.set(start,result);
  return result;
}

const palette=(stops:number[][])=>Array.from({length:256},(_,j)=>{
  const k=j*(stops.length-1)/255, i=Math.min(stops.length-2,Math.floor(k));
  return stops[i]!.map((x,d)=>x+(stops[i+1]![d]!-x)*(k-i));
});
const heat=palette([[17,15,22],[38,34,72],[53,87,133],[37,166,171],[185,224,184],[255,185,105],[255,250,225]]);
const diverge=palette([[69,200,255],[41,124,172],[22,43,66],[16,17,27],[89,44,43],[215,93,50],[255,223,142]]);
// Clamp once as ImageData does. Both word views use native byte order.
// Keep the original floating-point colours for lighting and gradients.
function packedPalette(table:number[][]){
  const bytes=new Uint8ClampedArray(table.length*4);
  table.forEach((rgb,i)=>{bytes.set(rgb,i*4);bytes[i*4+3]=255;});
  return new Uint32Array(bytes.buffer);
}
const heatPixels=packedPalette(heat),divergePixels=packedPalette(diverge);
const offscreen=document.createElement("canvas");
function raster(c:ReturnType<typeof plot>,w:number,h:number,x:number,y:number,width:number,height:number,
                color:(i:number,j:number)=>number,table:Uint32Array){
  offscreen.width=w;offscreen.height=h;
  const g=offscreen.getContext("2d")!,image=g.createImageData(w,h);
  const pixels=new Uint32Array(image.data.buffer,image.data.byteOffset,w*h);
  for(let i=0;i<w;i++)for(let j=0;j<h;j++){
    const pixel=table[clamp(Math.round(color(i,j)),0,255)];
    if(pixel===undefined)throw new TypeError("Invalid raster colour");
    pixels[j*w+i]=pixel;
  }
  g.putImageData(image,0,0);c.g.drawImage(offscreen,x,y,width,height);
}
function caption(c:ReturnType<typeof plot>,head:string,detail:string){
  const {g,w}=c;
  g.fillStyle=paper;g.font="italic 23px Fraunces, Georgia";g.fillText(head,18,31,w-35);
  g.font="11px Jet,monospace";g.fillStyle=mint;g.fillText(detail,18,55,w-35);
}
function marker(g:CanvasRenderingContext2D,x:number,y:number){
  g.strokeStyle="#fff5de";g.beginPath();g.arc(x,y,5,0,Math.PI*2);g.stroke();
  g.fillStyle=paper;g.fillRect(x-1,y-1,2,2);
}

// Orthographic surface, painted back to front in vertical strips. Keep
// the mesh and colour buffers across frames, including 6 kHz sweeps.
// Invert the projected strips under the pointer to select a visible cell.
const surface=document.createElement("canvas");
const levels=new Float32Array(mapWidth*mapHeight);
let reliefImage:ImageData|undefined;
function relief(c:ReturnType<typeof plot>,p:(x:number,y:number)=>number,point:Point,
  map:Float32Array,tilt:number){
  const {g,w,h}=c,n=levels.length;
  const a=Math.min(1120,Math.ceil(w*1.25)),b=Math.min(580,Math.ceil((h-116)*1.35));
  if(!reliefImage||a!==surface.width||b!==surface.height){
    surface.width=a;surface.height=b;reliefImage=new ImageData(a,b);
  }
  const pixels=reliefImage.data;pixels.fill(0);
  const norm=1/Math.asinh(1.5/.08);
  for(let j=0;j<86;j++)for(let i=0;i<201;i++)
    levels[j*201+i]=clamp(Math.asinh(p(i,j)/.08)*norm,-1,1);
  const shift=tilt/100,scale=a*.78,lo=64,H=h-116;
  const px=Math.round(a*point.x),py=(h*point.y-lo)*b/H;
  const X=(x:number,z:number)=>a*.5+scale*(x/200-.5)+a*shift*(.5-z/85);
  const zero=(z:number)=>b*(.26+.48*z/85);
  const Y=(z:number,s:number)=>zero(z)-b*.25*s;
  let col=100,row=40,nearest=Infinity;
  for(let x=0;x<a;x++){
    let prior=0,v=0,entered=false;
    for(let z=0;z<86;z++){
      const u=(x-X(0,z))*200/scale;
      if(u<0||u>200)continue;
      const i=Math.min(199,Math.floor(u)),k=i+201*z;
      const slope=levels[k+1]!-levels[k]!;
      const level=levels[k]!+slope*(u-i),y=Y(z,level);
      if(entered){
        const dy=y-prior;
        const light=clamp(1.14+slope*2.8+(level-v)*1.8,.55,1.45);
        const start=Math.max(0,Math.floor(Math.min(prior,y)));
        const end=Math.min(b-1,Math.floor(Math.max(prior,y)));
        const edge=z%10===0||Math.abs(u-Math.round(u/10)*10)<.19;
        const dist=(x-px)**2+Math.max(0,start-py,py-end)**2;
        if(dist<=nearest){nearest=dist;col=Math.round(u);row=z;}
        for(let yy=start;yy<=end;yy++){
          const t=dy===0?1:clamp((yy-prior)/dy,0,1),s=v+(level-v)*t;
          const shade=diverge[Math.round((s+1)*127.5)]!;
          const wire=edge&&(yy===end||z%10!==0)?30:0;
          const contour=Math.abs(5*s-Math.round(5*s))<.032?26:0;
          const offset=4*(yy*a+x);
          pixels[offset]=shade[0]!*light+wire+contour;
          pixels[offset+1]=shade[1]!*light+wire+contour;
          pixels[offset+2]=shade[2]!*light+wire+contour;
          pixels[offset+3]=255;
        }
      }
      entered=true;prior=y;v=level;
    }
  }
  surface.getContext("2d")!.putImageData(reliefImage,0,0);
  g.drawImage(surface,0,lo,w,H);
  const U=(x:number,z:number)=>X(x,z)*w/a;
  const V=(x:number,z:number)=>lo+Y(z,levels[x+201*z]!)*H/b;
  g.lineWidth=1;g.strokeStyle="#fff8";
  g.beginPath();
  for(let i=0;i<=200;i++)g.lineTo(U(i,row),V(i,row));
  g.stroke();g.beginPath();
  for(let j=0;j<86;j++)g.lineTo(U(col,j),V(col,j));
  g.stroke();
  for(const [x,z,name] of [[100,15,"Side"],[150,60,"Axis"],[100,60,"Bell"]] as const){
    const u=U(x,z),v=V(x,z);
    g.fillStyle="#10141bde";g.beginPath();g.roundRect(u-20,v-31,40,18,6);g.fill();
    g.fillStyle=paper;g.textAlign="center";g.fillText(name,u,v-18);
    marker(g,u,v);
  }
  marker(g,U(col,row),V(col,row));
  const k=row*201+col,holes=map[k]!,bell=map[n+k]!,sum=holes+bell;
  const read=(q:number)=>(q*1000).toFixed(1);
  g.textAlign="left";
  caption(c,"Interference in the air",(col-100)+" cm along   /   "+(60-row)+" cm front   /   "+read(p(col,row))+" mPa");
  g.fillStyle=holes*bell<0?gold:mint;
  g.fillText("Holes "+read(holes)+"   +   Bell "+read(bell)+"   =   "+read(sum)+" mPa",16,h-33,w-32);
  return true;
}

export function soundscapeStatus(message:string){
  caption(plot("lab"),"Air around the instrument",message);
}

export function soundscape(b:Frame,lab:Lab,part:string,point:Point,raised:boolean,tilt:number){
  const c=plot("lab"),{g,w,h}=c;
  const map=lab.field(b.take,b.f,b.moment,b.sample);
  if(typeof map==="string"){caption(c,"Air around the instrument",map);return false;}
  const width=Math.min(w-22,(h-132)*mapWidth/mapHeight),height=width*mapHeight/mapWidth;
  const l=(w-width)/2,t=62+(h-126-height)/2;
  const n=mapWidth*mapHeight;
  const pressure=(i:number,j:number)=>(part==="bell"?0:map[i+j*mapWidth]!)+(part==="holes"?0:map[n+i+j*mapWidth]!);
  if(raised && h>140)return relief(c,pressure,point,map,tilt);
  raster(c,mapWidth,mapHeight,l,t,width,height,(x,y)=>{
    const p=pressure(x,y);return 127.5+127*Math.asinh(p/.08)/Math.asinh(1.5/.08);
  },divergePixels);
  const x=clamp(Math.round((point.x*w-l)*200/width),0,200),y=clamp(Math.round((point.y*h-t)*85/height),0,85);
  const X=(a:number)=>l+(a+1)*width/2,Y=(z:number)=>t+(.6-z)*height/.85;
  const py=Y(0),tail=X(-b.profile.length),end=X(0);
  g.strokeStyle="#ffffff1c";g.lineWidth=1;
  for(let j=-4;j<=4;j++)g.strokeRect(X(j/4),t,1,height);
  for(let j=-1;j<=2;j++)g.strokeRect(l,Y(j/4),width,1);
  g.lineWidth=5;g.strokeStyle="#110f14";g.beginPath();g.moveTo(tail,py);g.lineTo(end,py);g.stroke();
  g.strokeStyle=paper;g.lineWidth=1;g.stroke();
  for(let j=0;j<24;j++){
    const hole=b.profile.holes[j]!;
    g.fillStyle=b.row[KEYS+j]!>.5?mint:"#473022";
    g.fillRect(X(hole.x-b.profile.length)-1,py-3,2,6);
  }
  marker(g,X(0),Y(.45));marker(g,X(.5),py);
  g.fillStyle=paper;g.fillText("side",X(0)+8,Y(.45)-4);g.fillText("axis",X(.5)+8,py-4);
  const px=X(x*.01-1),pz=Y(.60-y*.01);
  g.strokeStyle="#efdfcd88";g.beginPath();g.moveTo(px,t);g.lineTo(px,t+height);
  g.moveTo(l,pz);g.lineTo(l+width,pz);g.stroke();marker(g,px,pz);
  caption(c,"Where does the sound go?",(x-100)+" cm axial  /  "+(60-y)+" cm front  /  "+(pressure(x,y)*1000).toFixed(1)+" mPa");
  g.fillStyle=mint;g.fillText("−1.5 Pa",l,h-44);
  g.fillStyle=gold;g.textAlign="right";g.fillText("+1.5 Pa",l+width,h-44);
  g.textAlign="center";g.fillStyle=paper;g.fillText("2 m across · 1.4 kHz limit",w/2,h-44,width-106);
  return true;
}

// All time columns and the cursor share the same logarithmic frequency axis.
const historyRows=168;
const historyBins=Uint16Array.from({length:historyRows},(_,y)=>
  Math.round(100*40**(1-y/(historyRows-1))*spectrumSize/RATE));

export function history(b:Frame,point:Point,centre:number){
  const c=plot("lab"),{g,w,h}=c;
  const width=w-60,height=h-120,L=45,T=70;
  const rows=historyRows,n=201;
  const first=clamp(Math.floor(b.f/240)-100,b.from/240,Math.floor((b.from+b.signal.length)/240)-n);
  const data=Array.from({length:n},(_,i)=>spec(b,(first+i)*240));
  const db=(x:number,y:number)=>data[x]![y]??NaN;
  raster(c,n,rows,L,T,width,height,(x,y)=>255*(db(x,y)+78)/84,heatPixels);
  const hzY=(f:number)=>T+height*(1-Math.log(f/100)/Math.log(40));
  const tone=pitch(b);
  if(centre){
    g.fillStyle="#0809119e";
    const a=hzY(Math.min(4000,centre*1.087)),b0=hzY(Math.max(100,centre*.92));
    g.fillRect(L,T,width,a-T);g.fillRect(L,b0,width,T+height-b0);
    g.fillStyle=gold;g.fillRect(L,hzY(centre),width,1.4);
  }
  if(tone){
    g.strokeStyle="#fff9";g.fillStyle=paper;g.setLineDash([2,5]);g.textAlign="right";
    for(let j=1;j<=12 && j*tone<4000;j++){
      const yy=hzY(j*tone);
      if(yy>T+height)continue;
      g.beginPath();g.moveTo(L,yy);g.lineTo(L+width-22,yy);g.stroke();
      g.fillText(j+"×",L+width,yy+3);
    }
    g.setLineDash([]);
  }
  g.textAlign="right";g.fillStyle=paper;g.strokeStyle="#fff2";
  for(const f of [100,200,400,800,1600,3200]){
    const y=T+height*(1-Math.log(f/100)/Math.log(40));
    g.fillText(String(f),L-7,y+4);g.strokeRect(L,y,width,.5);
  }
  const x=clamp(Math.round((point.x*w-L)*200/width),0,200), y=clamp(Math.round((point.y*h-T)*(rows-1)/height),0,rows-1);
  g.fillStyle="#fffbd9";g.fillRect(L+width*(b.f/240-first)/200,T,1.4,height);
  marker(g,L+x*width/200,T+y*height/(rows-1));
  g.textAlign="left";g.fillText((first/200).toFixed(2)+" s",L,h-33);
  g.textAlign="right";g.fillText(((first+200)/200).toFixed(2)+" s",w-16,h-33);
  g.textAlign="center";g.fillText("−78 to +6 dB re 1 Pa",w/2,h-33);
  g.textAlign="left";caption(c,"The colour of a note",((first+x)/200).toFixed(3)+" s  /  "+Math.round(historyBins[y]!*RATE/spectrumSize)+" Hz  /  "+db(x,y).toFixed(1)+" dB re 1 Pa");
}

export function resonances(b:Frame,curves:Float64Array[]|undefined,point:Point){
  const c=plot("lab"),{g,w,h}=c;
  if(!curves){caption(c,"The register vent",fingers(b.row)===undefined?"Pads in transit · waiting for a steady fingering":"Sending pulses through two unplayed bores…");return;}
  const L=37,T=83,W=w-L-18,H=h-T-64;
  const max=1800,measured=pitch(b);
  const idx=point.x<0?clamp(Math.round((measured||440)/binHz),1,Math.floor(max/binHz)):clamp(Math.round((point.x*w-L)/W*max/binHz),1,Math.floor(max/binHz));
  const mag=(x:number)=>Math.log10(Math.max(.1,x/1e6));
  const x=(i:number)=>L+i*binHz/max*W;
  const y=(v:number)=>T+H*(1-clamp((mag(v)+1)/3,0,1));
  g.fillStyle=paper;g.strokeStyle="#ffffff23";g.textAlign="center";
  for(let i=0;i<=max;i+=w<500?600:300){
    const xx=x(i/binHz);g.fillText(String(i),xx,h-43);g.strokeRect(xx,T,.5,H);
  }
  g.textAlign="right";
  for(const m of [1,10,100]){g.fillText(String(m),L-6,y(m*1e6)+3);g.strokeRect(L,y(m*1e6),W,.5);}
  for(let j=0;j<2;j++){
    const a=curves[j]!,open=j===1;
    g.lineWidth=(!!(fingers(b.row)!&vent)===open)?2.8:1.3;
    g.strokeStyle=open?gold:mint;
    g.beginPath();
    for(let k=1;k*binHz<=max;k++)g.lineTo(x(k),y(a[k]!));
    g.stroke();
    if(!!(fingers(b.row)!&vent)===open){
      let edge=L-40;
      for(let k=2;k*binHz<max-30;k++){
        if(a[k]!<4e6||a[k]!<a[k-1]!||a[k]!<=a[k+1]!||x(k)-edge<51)continue;
        edge=x(k);
        g.textAlign="center";g.fillStyle=open?gold:mint;
        g.fillText(String(Math.round(k*binHz)),x(k),Math.max(T+11,y(a[k]!)-12));
      }
    }
    marker(g,x(idx),y(a[idx]!));
  }
  if(measured){
    g.fillStyle=gold;g.textAlign="center";
    g.fillText("Sounding  "+Math.round(measured)+" Hz  ·  "+(fingers(b.row)!&vent?"vent open":"vent shut"),w/2,h-16);
  }
  g.fillStyle="#fbe2be88";g.fillRect(x(idx),T,1,H);
  g.textAlign="left";caption(c,"The register vent · impedance",Math.round(idx*binHz)+" Hz     "+(curves[0]![idx]!/1e6).toFixed(1)+" shut  /  "+(curves[1]![idx]!/1e6).toFixed(1)+" open   ·   MPa·s/m³");
  g.fillStyle=mint;g.fillText("Shut",L,73);g.fillStyle=gold;g.fillText("Open",L+62,73);
  g.textAlign="right";g.fillStyle=paper;g.fillText("Frequency · Hz",w-15,73);
}
// The two 44-cell estimates include a pocket beyond the reed. The
// 40-cell MRI tract ends at the reed. The probe reserves 44 area slots
// for both layouts, so the pressure offset is independent of n.
export function airway(b:Frame,point:Point){
  const c=plot("lab"),{g,w,h}=c, {row}=b;
  const n=row[AIRWAY+2]!,L=21,W=w-42,mid=h*.35;
  if(n!==44 && n!==40){caption(c,"The player’s airway","No airway profile for this voicing");return;}
  const pocket=n===44;
  const pick=clamp(Math.floor((w*point.x-L)*n/W),0,n-1);
  const x=(j:number)=>L+(j+.5)*W/n;
  const radius=(j:number)=>Math.sqrt(row[AIRWAY+3+j]!/Math.PI);
  const p=(j:number)=>row[AIRWAY+47+j]!;
  const dy=(i:number)=>radius(i)*Math.min(W/row[THROAT]!,h*10);
  const color=(q:number)=>diverge[clamp(Math.round(127.5+127*q/600),0,255)]!;
  // A shaded cross-section uses the signed pressure of each cell.
  const body=new Path2D();
  for(let j=0;j<n;j++)body.lineTo(x(j),mid-dy(j));
  for(let j=n-1;j>=0;j--)body.lineTo(x(j),mid+dy(j));
  body.closePath();g.save();g.clip(body);
  for(let j=0;j<n;j++){
    const rgb=color(p(j)).map(Math.round).join(",");
    const r=dy(j),fill=g.createLinearGradient(0,mid-r,0,mid+r);
    fill.addColorStop(0,"rgba("+rgb+",.45)");fill.addColorStop(.32,"rgb("+rgb+")");
    fill.addColorStop(.55,"rgba("+rgb+",.9)");fill.addColorStop(1,"rgba("+rgb+",.4)");
    g.fillStyle=fill;g.fillRect(x(j)-W/(2*n),mid-h/3,W/n+.5,h*2/3);
  }
  g.restore();g.strokeStyle="#f4e3d9aa";g.stroke(body);
  g.beginPath();
  for(let i=0;i<n;i++)g.lineTo(x(i),mid-h*.14*clamp(p(i)/600,-1,1));
  g.lineWidth=1.4;g.strokeStyle=paper;g.stroke();
  g.fillStyle=gold;g.fillRect(x(n-(pocket?3:1)),mid-.155*h,1,.31*h);
  g.fillText("Glottis",L,h*.54);g.textAlign="right";g.fillText(pocket?"Reed  /  pocket":"Reed",w-L,h*.54);
  g.textAlign="left";g.fillStyle=paper;
  const Y=.65*h,H=h*.23;
  if(b.moment>=0){
    g.fillText("Pressure across 30 ms   ↓",L,Y-10);
    raster(c,n,180,L,Y,W,H,(i,j)=>127.5+127*b.fields[b.start+j]![AIRWAY+47+i]!/600,divergePixels);
    g.fillStyle=paper;g.fillRect(L,Y+H*(b.sample+.5)/180,W,1);
  }else{
    g.fillText("Mouth  /  bore   ·   last 16 ms   →",L,Y-10);
    for(const bore of [false,true]){
      g.strokeStyle=bore?mint:gold;g.beginPath();
      for(let j=0;j<96;j++){
        const k=Math.max(0,Math.floor((b.f-b.from)/8)-95+j);
        const q=b.action[5*k]!-(bore?b.sweep[3*k]!:0);
        g.lineTo(L+W*j/95,Y+H*clamp((5500-q)/8500,0,1));
      }
      g.stroke();
    }
    g.fillStyle="#fffd";g.fillRect(L,Y+H*5500/8500,W,1);
  }
  g.fillStyle="#efe8dd99";g.fillRect(x(pick),mid-.16*h,1,b.moment>=0?Y+H-mid+.16*h:h*.32);
  marker(g,x(pick),mid-h*.14*clamp(p(pick)/600,-1,1));
  // The two tract states evolve separately. The probe supplies the
  // dominant one, with the squared transformer coefficient as its weight.
  const vowel=pocket?(row[AIRWAY]===5?"Ee":"Aw"):
    row[AIRWAY]===7?"Mid · short tube":row[AIRWAY]===8?"High · short tube":"High";
  const weight=row[AIRWAY+1]!;
  const title=vowel+" · from glottis to reed"+(weight<1?"  ("+Math.round(weight*100)+"%)":"");
  const reading="Cell "+(pick+1)+"  /  "+Math.round(Math.PI*radius(pick)**2*1e6)+" mm²  /  "+Math.round(p(pick))+" Pa";
  caption(c,title,reading);
  get("lab").setAttribute("aria-label",title+" · "+reading);
}

// Four conjugate pairs at the mouthpiece. The beam sweeps its own
// volume as it flexes. Its sign matters even when the slit is closed.
function portPowers(action:Float32Array,sweep:Float32Array,i:number,p:Float64Array) {
  const mouth=action[5*i]!, drop=sweep[3*i]!, jet=sweep[3*i+1]!, swept=action[5*i+1]!;
  p[0]=mouth*(jet+swept);
  p[1]=(mouth-drop)*(jet+swept);
  p[2]=drop*jet;
  p[3]=drop*swept;
}
const hz=RATE/8;
export function contactHistory(power:Float32Array,prefix:number[]){
  const work=new Float64Array(power.length+4);
  work.set(prefix);
  for(let i=0;i<power.length;i++)work[i+4]=work[i]!+power[i]!/hz;
  return work;
}
export const span=144;
export function workStart(at:number,total:number){
  return clamp(at-span/2,0,total-span);
}
export function workPlot(b:Frame,work:Float64Array,average:number){
  const c=plot("lab"),{g,w,h}=c,at=Math.floor((b.f-b.from)/8),n=b.action.length/5;
  const first=workStart(at,n),x=(i:number)=>18+(i-first)*(w-36)/(span-1);
  const row=(h-104)/4,read=(j:number,i:number)=>work[4*(i+1)+j]!;
  const instant=new Float64Array(4);
  const mean=(j:number,i:number)=>{
    if(average===1){portPowers(b.action,b.sweep,i,instant);return 1000*instant[j]!;}
    const start=Math.max(0,i-average+1);
    return 1000*hz*(read(j,i)-read(j,start-1))/(i-start+1);
  };
  const values=["From mouth","Into bore","Into jet","Into reed"];
  const colors=[gold,mint,"#ffa993","#cba5fc"];
  const signed=(v:number)=>Math.abs(v)<.005?"0.00":(v>0?"+":"")+v.toFixed(2);
  caption(c,"Where the breath goes",((at+b.from/8)/hz).toFixed(5)+" s   /   "+(average===1?"One sample":average/6+" ms mean")+"   /   Work so far");
  for(let j=0;j<4;j++){
    const y=71+j*row, zero=y+16+(900/1150)*(row-21),color=colors[j]!;
    const level=(i:number)=>zero-(row-21)*mean(j,i)/1150;
    g.textAlign="left";g.fillStyle=color;
    g.font="500 13px Inter, sans-serif";g.fillText(values[j]!,18,y+10);
    g.font="11px Jet,monospace";g.textAlign="right";
    g.fillText(signed(mean(j,at))+" mW",w*.62,y+10);
    g.fillStyle=paper;g.fillText(read(j,at).toFixed(4)+" J",w-18,y+10);
    g.fillStyle="#ffffff0b";g.fillRect(18,y+15,w-36,row-19);
    g.fillStyle="#ffffff32";g.fillRect(18,zero,w-36,1);
    for(let i=first;i<first+span;i++)if((i+b.from/8)%12===0)g.fillRect(x(i),y+15,1,row-19);
    g.save();g.beginPath();g.rect(18,y+15,w-36,row-19);g.clip();
    g.beginPath();g.moveTo(18,zero);
    for(let i=first;i<first+span;i++)g.lineTo(x(i),level(i));
    g.lineTo(w-18,zero);g.fillStyle=color+"35";g.fill();
    g.save();g.beginPath();g.rect(18,zero,w-36,row);g.clip();
    g.beginPath();g.moveTo(18,zero);
    for(let i=first;i<first+span;i++)g.lineTo(x(i),level(i));
    g.lineTo(w-18,zero);g.fillStyle="#469cff99";g.fill();g.restore();
    g.beginPath();
    for(let i=first;i<first+span;i++)g.lineTo(x(i),level(i));
    g.strokeStyle=color;g.lineWidth=1.4;g.stroke();g.restore();
    g.fillStyle=paper;g.fillRect(x(at),y+15,1,row-19);
    marker(g,x(at),level(at));
  }
  g.fillStyle=paper;g.textAlign="left";
  g.fillText("24 ms   →   Grid 2 ms   /   +900 to −250 mW",18,h-15,w-36);
}
