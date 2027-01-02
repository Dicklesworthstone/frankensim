import {clamp,score,lastBefore,type Event} from "./card";
import {SR,duration,read,type Take,type Trace} from "./take";
import type {Stream} from "./stream";

const gold="#f5ce8d",aqua="#88e3ca";
export function context(canvas:HTMLCanvasElement,limit=2){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const k=Math.min(limit,Math.max(1.5,devicePixelRatio));
  if(canvas.width!==Math.round(w*k)||canvas.height!==Math.round(h*k)){
    canvas.width=Math.round(w*k);canvas.height=Math.round(h*k);
  }
  const g=canvas.getContext("2d")!;
  g.setTransform(k,0,0,k,0,0);g.clearRect(0,0,w,h);
  return {g,w,h};
}

export const time=(t:number)=>"0:"+t.toFixed(2).padStart(5,"0");
export const titles=["Two replies","First ascent","Palm keys","The turn","Second ascent","A different turn",
  "High calls","Across the break","Slap tongue","The long line","Two echoes","Leap","To the bell","Repeated strokes","Final flourish"];

export function ribbon(canvas:HTMLCanvasElement,take:Take|undefined,t:number,loop:number[]|null){
  const {g,w,h}=context(canvas);
  const x=(s:number)=>s*w/duration;
  const floor=h*.74,y=floor*.52;
  g.font="10px Jet, monospace";
  for(let i=0;i<=duration;i++){
    const tick=i%(w>1000?4:w>580?5:10)===0;
    g.fillStyle=tick?"#7f9fa350":"#7f9fa321";
    g.fillRect(x(i),floor,tick?1:.6,tick?6:3);
    if(tick){
      g.fillStyle="#83999b";
      g.textAlign=i===0?"left":i===duration?"right":"center";
      g.fillText("0:"+String(i).padStart(2,"0"),x(i),h-4);
    }
  }
  if(loop){
    g.fillStyle="#ffd99312";g.fillRect(x(loop[0]!),1,x(loop[1]!-loop[0]!),floor);
  }
  if(take){
    const peaks=take.manifest.peaks;
    for(let i=0;i<w;i+=1.94){
      const a=Math.floor(i*peaks.length/w),b=Math.ceil((i+1.94)*peaks.length/w);
      let peak=0;
      for(let j=a;j<b;j++)peak=Math.max(peak,peaks[j]??0);
      const l=.62+Math.min(1,Math.sqrt(peak/20800))*floor*.48;
      g.fillStyle=i<x(t)?"#eec67eab":"#70baa77f";g.fillRect(i,y-l,1.31,2*l);
    }
  }
  g.shadowBlur=4;g.shadowColor="#071314";
  for(const n of score){
    const dy=1-(n.midi-55)/34;
    g.fillStyle=n.end<=t?gold:n.start<=t?"#ffffff":"#f5dcaa";
    g.beginPath();
    g.roundRect(x(n.start),3+dy*(floor-5),Math.max(1.86,x(n.end-n.start)),2.65,1.15);
    g.fill();
  }
}

export function signals(pressure:HTMLCanvasElement,gap:HTMLCanvasElement,data:Take|Stream,time:number,tip?:Trace){
  const live="breath" in data,p=live?data.breath:data.overview;
  const window=live?p.first+p.rows-233:clamp(Math.round(time*125)-141,0,p.rows-233);
  const traces=(canvas:HTMLCanvasElement,value:(a:number)=>number,c:string,marker:number)=>{
    const {g,w,h}=context(canvas);
    if(!w||!h)return;
    for(let j=1;j<=3;j++){
      g.fillStyle="#adc7ca1a";g.fillRect(0,h*j/3-2,w,.7);
    }
    const line=new Path2D();
    for(let i=0;i<w;i++)line.lineTo(i,h-2-clamp(value(i/w))*(h-5));
    g.strokeStyle=c;g.lineWidth=1.45;g.lineJoin="round";g.stroke(line);
    line.lineTo(w,h);line.lineTo(0,h);
    const grad=g.createLinearGradient(0,0,0,h);
    grad.addColorStop(0,c+"42");grad.addColorStop(1,c+"02");g.fillStyle=grad;g.fill(line);
    const mx=marker*w,my=h-2-clamp(value(marker))*(h-5);
    g.fillStyle=c+"66";g.fillRect(mx,0,1,h);g.fillStyle=c;
    g.beginPath();g.arc(mx,my,2.5,0,2*Math.PI);g.fill();
  };
  traces(pressure,u=>read(p,live?0:320,window+Math.floor(232*u))/5000,aqua,live?1:(time*125-window)/232);
  const sample=Math.round(time*SR);
  if(tip&&sample>=tip.first&&sample<tip.first+tip.rows){
    const a=clamp(sample-193,tip.first,tip.first+tip.rows-391);
    traces(gap,u=>read(tip,3,a+Math.floor(390*u))/.0007,gold,(sample-a)/390);
  }else{
    // Travel of the valve's equilibrium position. Switch to an actual
    // sample-level trace as soon as this second arrives.
    traces(gap,u=>live?data.row[84]!/.0007:read(p,84,window+Math.floor(232*u))/.0007,gold,live?1:(time*125-window)/232);
  }
}

export function heading(note:Event|undefined,t:number){
  const n=note??lastBefore(t)??score[0]!;
  return [n.group,titles[n.group.charCodeAt(0)-65]!] as const;
}
