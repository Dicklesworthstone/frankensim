import {pressureLines,peakFrequency} from "./pressureSpectrum";
import {names,type Frame,type Take} from "./doubleBassRecital";
import type {Transport} from "./doubleBassTransport";
import {trace,type Probes,type Trace} from "./doubleBassProbes";

type Context=CanvasRenderingContext2D;
const gold="#ffc779",mint="#8fe1c4",white="#f3f1e9",dim="#adc4c2",blue="#99bbfa";
const colors=[gold,mint,blue,"#faa794"];
const clamp=(v:number)=>Math.min(1,Math.max(0,v));
const label=(key:string,v:string)=>{
  const el=document.getElementById(key)!;
  if(el.textContent!==v)el.textContent=v;
};
const ctx=(key:string)=>document.getElementById(key) as HTMLCanvasElement;
export function fit(c:Context){
  const el=c.canvas,w=el.clientWidth,h=el.clientHeight;
  if(!w||!h)return;
  const d=Math.min(2.5,Math.max(1,devicePixelRatio));
  const width=Math.round(w*d),height=Math.round(h*d);
  if(el.width!==width||el.height!==height){el.width=width;el.height=height;}
  c.setTransform(width/w,0,0,height/h,0,0);
  c.clearRect(0,0,w,h);
  return {w,h};
}
const number=(v:number)=>Number.isFinite(v)?(v>0?"+":"")+v.toFixed(3):"—";
function cursor(c:Context,x:number,y:number,h:number,color=white){
  c.fillStyle=color;c.fillRect(x-.55,y,1.1,h);
}
function grid(c:Context,w:number,h:number,left=0,top=0){
  c.fillStyle="#8faeb523";
  for(let i=0;i<=8;i++)c.fillRect(left+Math.round(w*i/8),top,1,h);
  for(let i=0;i<=4;i++)c.fillRect(left,top+Math.round((h-1)*i/4),w,1);
}

// Keep both signs of a very short excursion even below a screen pixel.
function plot(c:Context,first:number,last:number,sample:(i:number)=>number,color:string,base:number,
              second?:(i:number)=>number){
  const size=fit(c);
  if(!size)return;
  const {w,h}=size;
  let peak=base;
  for(let i=first;i<=last;i++){
    const v=sample(i),q=second?.(i)??0;
    if(Number.isFinite(v))peak=Math.max(peak,Math.abs(v));
    if(Number.isFinite(q))peak=Math.max(peak,Math.abs(q));
  }
  grid(c,w,h);
  const y=(v:number)=>.5*h-(.5*h-5)*v/peak,x=(k:number)=>w*(k-first)/(last-first);
  const stroke=(read:(k:number)=>number,ink:string)=>{
    c.beginPath();
    let draw=false;
    for(let k=first;k<=last;k++){
      const value=read(k);
      if(!Number.isFinite(value)){draw=false;continue;}
      if(!draw)c.moveTo(x(k),y(value));
      else c.lineTo(x(k),y(value));
      draw=true;
    }
    c.lineWidth=1.4;c.lineJoin="round";c.strokeStyle=ink;c.stroke();
    const here=read(0);
    if(Number.isFinite(here)){
      c.beginPath();c.arc(x(0),y(here),3.2,0,2*Math.PI);c.fillStyle=ink;c.fill();
    }
  };
  if(second)stroke(second,blue);
  stroke(sample,color);
  cursor(c,x(0),0,h,"#fdfdeb99");
}

const meter=["Traction","Slip speed","Normal load","Heat rise","Bridge pull","Bridge normal","Pad force","Wire speed"];
export const quantities=meter;
export function detail(data:Trace,lane:number,field:number){
  const k=16*lane,n=Math.round(.012*data.rate);
  const a=(i:number)=>data.at(k,i),b=(i:number)=>data.at(k+1,i);
  const r=(i:number)=>data.at(k+2,i),s=(i:number)=>data.at(k+3,i);
  const rows:[(i:number)=>number,string,number,((i:number)=>number)?][]=[
    [r,"N",.075,s],[i=>data.at(k+4,i),"m/s",.1,i=>data.at(k+5,i)],
    [a,"N",.1,b],[i=>data.at(k+10,i),"K",2],
    [i=>data.at(64+lane,i),"N",.05],[i=>data.at(68+lane,i),"N",.05],
    [i=>data.at(k+6,i),"N",.03,i=>data.at(k+7,i)],
    [i=>data.at(k+8,i),"m/s",.05,i=>data.at(k+9,i)]
  ];
  const [read,unit,floor,other]=rows[field]!;
  plot(ctx("history").getContext("2d")!,-n,n,read,gold,floor,other);
  label("gauge",meter[field]!);
  label("value",(field===6?Math.hypot(read(0),other!(0)).toFixed(3):number(read(0)))+" "+unit);
  label("unit",data.rate===96000?"24 ms · every sample":"24 ms · 1 ms steps");
  const edge=field>=6?"Normal":"Board";
  if(other)label("touch",edge+" "+number(other(0))+" "+unit);
  label("probe-rate",data.rate===96000?"96 kHz":"1 kHz");
}

export const powerViews=["Four strings","One string","Force × speed"];
export function powerChart(c:Context,t:Take,f:Frame,bank:Probes,moving:boolean,lane:number,view:number){
  const data=bank.page(t,f,"power",moving),lo=f.step<96000?bank.read(t,"power",f.page-1,true):null;
  const radiation=bank.read(t,"radiation",0);
  const dimen=fit(c);
  if(!dimen||!data||!radiation)return;
  const tr=trace(1000,Math.floor(f.step/96),20,data,lo);
  const {w,h}=dimen;
  const start=62,end=h-64,top=70,axis=w<470?42:62,right=w-24;
  const dot=(k:number,j:number)=>tr.at(k,j)+tr.at(k+4,j);
  const watts=(k:number,j:number)=>1000*dot(k,j);
  const mean=(k:number,span=24)=>{
    let sum=0;
    for(let i=0;i<span;i++)sum+=dot(k,-i)||0;
    return 1000*sum/span;
  };
  label("probe-rate","1 kHz");
  label("gauge","Into bridge");
  label("value",number(mean(lane))+" mW");
  label("unit","1 s · marker averages 24 ms");
  label("touch",names[lane]!+" · signed");
  label("small","Air power");
  const at=Math.floor(f.time*t.fields!.flexRate);
  label("readout",(1000*radiation[Math.min(at,radiation.length-1)]!).toPrecision(3)+" mW");
  label("strip-key","All directions · modal estimate");
  label("sample","10 ms");
  plot(ctx("history").getContext("2d")!,-1000,0,j=>watts(lane,j),mint,.1);
  plot(ctx("strip").getContext("2d")!,-100,0,j=>1000*radiation[at+j]!,blue,.1);
  const mono=w<470?"10px Menlo, monospace":"12px Menlo, monospace";
  c.font=mono;
  if(view===2){
    const loads=bank.page(t,f,"load",moving);
    if(!loads)return;
    const last=f.step<96000?bank.read(t,"load",f.page-1,true):null;
    const terms=trace(1000,Math.floor(f.step/96),80,loads,last);
    const a=(i:number)=>terms.at(64+lane,i), b=(i:number)=>terms.at(72+lane,i)*1000;
    let force=.05,speed=.1;
    for(let i=-120;i<=0;i++){force=Math.max(force,Math.abs(a(i))||0);speed=Math.max(speed,Math.abs(b(i))||0);}
    const dx=(right-axis)*.47/force,dy=(end-top)*.47/speed;
    const x=(v:number)=>(axis+right)/2+v*dx,y=(v:number)=>(top+end)/2-v*dy;
    for(const sign of [1,-1]){
      c.fillStyle="#8fe1c410";c.fillRect(x(0),y(0),sign*(right-axis)*.5,-sign*(end-top)*.5);
    }
    grid(c,right-axis,end-top,axis,top);
    c.fillStyle=dim;c.textAlign="center";
    c.fillText("Lateral force  ±"+force.toPrecision(3)+" N",x(0),end+20);
    c.save();c.translate(axis-14,y(0));c.rotate(-Math.PI/2);
    c.fillText("Speed  ±"+speed.toPrecision(3)+" mm/s",0,0);c.restore();
    c.textAlign="right";c.fillText("IN",right-9,top+18);c.fillText("OUT",right-9,end-9);
    for(let i=-119;i<=0;i++){
      c.beginPath();c.moveTo(x(a(i-1)),y(b(i-1)));c.lineTo(x(a(i)),y(b(i)));
      c.globalAlpha=.1+.87*((i+120)/120)**2;c.lineWidth=i>-15?2.6:1.3;
      c.strokeStyle=a(i)*b(i)>=0?mint:gold;c.stroke();
    }
    c.globalAlpha=1;c.beginPath();c.arc(x(a(0)),y(b(0)),4,0,2*Math.PI);c.fillStyle=white;c.fill();
    return;
  }
  const window=700,one=view===1,compact=w<500;
  const labels=one?["Bow","Heat","Finger","Bridge"]:names;
  const row=(end-start)/4;
  const curves=new Float32Array(4*(1+window));
  const read=(k:number,j:number)=>one&&k<3?1000*tr.at(8+4*k+lane,j):watts(one?lane:k,j);
  let height=.05;
  for(let k=0;k<4;k++){
    let sum=0;
    for(let j=-window-23;j<=0;j++){
      sum+=read(k,j)||0;
      if(j<=-window-1)continue;
      if(j>-window)sum-=read(k,j-24)||0;
      curves[k*(1+window)+j+window]=sum/24;
      height=Math.max(height,Math.abs(sum/24));
    }
  }
  const left=one?(compact?65:87):(compact?39:58);
  const xmax=right-(compact?57:105);
  for(let k=0;k<4;k++){
    const y=start+(k+.5)*row,ink=colors[k]!,selected=k===(one?3:lane);
    c.font=mono;c.fillStyle=selected?"#a3f7e610":"#ffffff03";
    c.fillRect(9,y-.47*row,w-18,.94*row);
    c.fillStyle="#70909040";c.fillRect(left,y,xmax-left,1);
    c.beginPath();
    const index=k*(1+window);
    for(let j=0;j<=window;j++){
      const v=curves[index+j]!;
      const y0=y-v*.377*row/height;
      c.lineTo(left+(xmax-left)*j/window,y0);
    }
    c.lineWidth=selected?2.2:1.5;c.strokeStyle=ink;c.stroke();
    cursor(c,xmax,y-.4*row,.8*row,"#ffffff60");
    c.fillStyle=ink;c.textAlign="right";
    c.fillText(curves[index+window]!.toFixed(compact?2:3)+(compact?"":" mW"),w-15,y+4);
    c.font=one?(compact?"14px Georgia":"18px Georgia"):"20px Georgia";
    c.textAlign="left";c.fillText(labels[k]!,14,y+6);
  }
  c.font=mono;c.textAlign="left";c.fillStyle=dim;
  c.fillText("−700 ms   ·   24 ms mean",14,end+21);
  c.textAlign="right";c.fillText("±"+height.toPrecision(3)+" mW",right,end+21);
}

const spectrumColors=["#09161f","#15334a","#215878","#188c93","#50c695","#efba69","#fff4c9"];
function palette(colors:string[]){
  return Array.from({length:256},(_,index)=>{
    const v=(colors.length-1)*index/255,i=Math.min(colors.length-2,Math.floor(v));
    const rgb=new Uint8ClampedArray(4);
    for(let j=0;j<3;j++){
      const n=(k:number)=>parseInt(colors[k]!.slice(1+2*j,3+2*j),16);
      rgb[j]=n(i)+(n(i+1)-n(i))*(v-i);
    }
    rgb[3]=255;return rgb;
  });
}
// Inspect the decoded pressure of the selected seat. A 171 ms window
// spans seven low-E cycles. Keep the 35 Hz region clear of the DC bin.
export function spectrumChart(redraw:()=>void,warn:(e:unknown)=>void){
  const n=8192,hop=960,lines=pressureLines(n,1200);
  const image=document.createElement("canvas");
  const nx=image.width=158,ny=image.height=248;
  const plotter=image.getContext("2d")!,pixels=plotter.createImageData(nx,ny);
  const ink=palette(spectrumColors);
  const samples=new Float32Array(n);
  const memo=new Map<number,{column:Uint8ClampedArray;peaks:Float32Array}>();
  let place="",previous=-1;
  const pending=new Set<string>();
  const hz=(fraction:number)=>32*Math.pow(200,1-fraction);
  function scan(t:Transport,id:number){
    const cached=memo.get(id);
    if(cached)return cached;
    const take=t.take,rate=take.rate,chunk=take.page*rate;
    const start=id*hop-n/2;
    let k=0;
    while(k<n){
      const at=start+k,j=Math.floor(at/chunk);
      const offset=at-j*chunk;
      const next=Math.min(n,k+chunk-offset);
      const buffer=t.sound(j);
      if(buffer){
        const x=buffer.getChannelData(0);
        for(let s=k;s<next;s++)samples[s]=x[offset+s-k]!*take.scalePa;
      }else if(j<0||j>=take.seconds/take.page)samples.fill(0,k,next);
      else{
        const file=take.files[t.seat]![j]!;
        if(!pending.has(file)){
          pending.add(file);
          void t.nearby(j).then(()=>{previous=-1;redraw();},warn).finally(()=>pending.delete(file));
        }
        return;
      }
      k=next;
    }
    const peaks=lines(samples);
    const column=new Uint8ClampedArray(ny*4);
    for(let y=0;y<ny;y++){
      const a=hz((y+.5)/ny)*n/rate,b=hz((y-.5)/ny)*n/rate;
      let level=0;
      for(let i=Math.round(a);i<=Math.round(b);i++)level=Math.max(level,peaks[i]!);
      const scale=clamp((20*Math.log10(Math.max(level,1e-6))+96)/96);
      column.set(ink[Math.round(scale*255)]!,4*y);
    }
    const result={column,peaks};
    memo.set(id,result);
    if(memo.size>3*nx)memo.delete(memo.keys().next().value!);
    return result;
  }
  return (c:Context,t:Transport,f:Frame,hover:number)=>{
    const d=fit(c);
    if(!d)return;
    const {w,h}=d,left=w<440?48:63,right=w-20,top=62,bottom=h-48;
    const take=t.take;
    const key=take.files[t.seat]![0]!;
    if(place!==key){
      place=key;previous=-1;memo.clear();
    }
    const id=Math.round(f.time*take.rate/hop);
    const now=104;
    if(previous!==id){
      previous=id;
      for(let x=0;x<nx;x++){
        const k=id+x-now;
        const row=k<0||k*hop>take.seconds*take.rate?undefined:scan(t,k);
        for(let y=0;y<ny;y++){
          const j=(y*nx+x)*4;
          if(row){
            for(let z=0;z<4;z++)pixels.data[j+z]=row.column[4*y+z]!;
          }else pixels.data.fill(0,j,j+4);
        }
      }
      plotter.putImageData(pixels,0,0);
    }
    c.drawImage(image,left,top,right-left,bottom-top);
    c.font="11px Menlo, monospace";
    c.textAlign="left";c.fillStyle=dim;
    c.fillText("−96",left,34);
    const end=Math.min(w-135,left+150);
    const scale=c.createLinearGradient(left+27,0,end,0);
    spectrumColors.forEach((ink,i)=>scale.addColorStop(i/(spectrumColors.length-1),ink));
    c.fillStyle=scale;c.fillRect(left+27,27,end-left-27,6);
    c.fillStyle=dim;c.fillText("0 dB re 1 Pa",end+8,34);
    const x=(v:number)=>left+(v+.5)/nx*(right-left),y=(freq:number)=>bottom-(bottom-top)*Math.log(freq/32)/Math.log(200);
    c.textAlign="right";
    c.font="11px Menlo, monospace";
    for(const freq of [40,80,160,320,640,1280,2560,5120]){
      c.fillStyle=dim;c.fillText(freq>=1000?(freq/1000).toFixed(2)+"k":String(freq),left-7,y(freq)+4);
      c.fillStyle="#fff2";c.fillRect(left,y(freq),right-left,1);
    }
    c.fillStyle=dim;c.fillText("Hz",left-7,top);
    c.textAlign="center";
    for(let i=-2;i<=1;i++){
      const at=x(now+i*50);
      cursor(c,at,top,bottom-top,i?"#fffeea38":white);
      c.fillText(i===0?"Now":i<0?i+" s":"+"+i+" s",Math.min(w-19,at),bottom+20);
    }
    const value=scan(t,id)?.peaks;
    if(!value)return;
    const unit=take.rate/n;
    const peak=peakFrequency(value,unit,5,value.length-3,.00002);
    label("gauge","Strongest line");label("value",peak?peak.toFixed(1)+" Hz":"—");
    label("probe-rate","48 kHz");label("unit","171 ms · Hann");label("touch",peak?(343.2045/peak).toFixed(2)+" m":"Quiet");
    let probe=peak;
    if(hover>=top&&hover<=bottom){
      probe=hz((hover-top)/(bottom-top));
      c.fillStyle="#f9bf7d";c.fillRect(left,hover,right-left,1);
    }
    const which=clamp((probe-32)/(6400-32));
    const index=Math.round((32+which*(6400-32))/unit);
    const box=ctx("history").getContext("2d")!,size=fit(box);
    if(size){
      grid(box,size.w,size.h);
      box.strokeStyle=gold;box.lineWidth=1.25;box.beginPath();
      for(let j=6;j<=1093;j++){
        const level=clamp((20*Math.log10(Math.max(value[j]!,1e-6))+96)/96);
        box.lineTo(size.w*Math.log(j*unit/32)/Math.log(200),size.h*(1-level));
      }
      box.stroke();
      cursor(box,size.w*Math.log(index*unit/32)/Math.log(200),0,size.h,blue);
    }
    label("small",Math.round(index*unit)+" Hz");
    label("readout",(1000*value[index]!).toPrecision(3)+" mPa");
    label("strip-key",t.seat==="pair"?"Left ear · 24 ms":"Receiver · 24 ms");
    label("sample","Pa");
    plot(ctx("strip").getContext("2d")!,-576,576,j=>{
      const s=Math.min(take.seconds*take.rate-1,Math.round(f.time*take.rate))+j;
      const p=Math.floor(s/(take.rate*take.page));
      return (t.sound(p)?.getChannelData(0)[s-p*take.page*take.rate]??NaN)*take.scalePa;
    },blue,.001);
  };
}
