// Millimetres on the very same centre line used by the acoustic receivers.
// The positive x axis points towards the audience, y up, z across the stage.
import {Vector3 as V} from "three";
import path from "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/path.tsv?raw";
import bore from "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/bore.tsv?raw";
import holes from "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/ports.tsv?raw";
import keys from "../../../../data/instruments/geometry/saxophone-soprano-curved-v1/fingerings.tsv?raw";
import notes from "../../../../data/instruments/phrases/saxophone-mercutio.tsv?raw";
import reed from "../../../../data/instruments/descriptions/saxophone/soprano.tsv?raw";

const rows=(text:string)=>text.trim().split(/\r?\n/).filter(s=>s&&!s.startsWith("#")).map(s=>s.split("\t"));
export const rad=Math.PI/180, tau=2*Math.PI;
const turns=rows(path).map(r=>({end:Number(r[1]),a:Number(r[2])*rad}));
const stock=rows(reed);
const value=(name:string,i:number)=>Number(stock.find(r=>r[0]===name)![i]);
const neck=1e3*value("chamber",2);
export const sections=rows(bore).map(r=>({s:neck+Number(r[1]),r:Number(r[2])/2}));
export const length=turns.at(-1)!.end;
export const skin=1e3*value("wall",1);
const throat=sections[0]!.r;
const apex=(Math.sqrt(12e9*value("chamber",1)/(Math.PI*neck)-3*throat*throat)-throat)/2;

// The slit has a skew edge. Height h is the signed centre reading, in mm.
// Integrate the open trapezoid (or the remaining triangle) as in Slit::straight.
const gauge=1e3*value("seat",3),web=value("webbed",1);
export const skew=1e3*value("seat",4),width=1e3*value("mode",2);
export const tipGauge=(gold:boolean)=>gold?web*gauge:gauge;
export function slit(h:number){
  const fraction=clamp((h+skew)/(2*skew));
  return {span:width*fraction,area:width*(h>=skew?h:fraction*fraction*skew)};
}
export const deflection=(u:number)=>u*u*(3-u)*.5;

export function radius(s:number){
  let u=0,r=apex;
  for(const p of sections){
    if(s<=p.s)return r+(p.r-r)*(s-u)/(p.s-u);
    r=p.r;u=p.s;
  }
  return r;
}

export function axis(s:number){
  let x=0,y=0,p=0,a=turns[0]!.a;
  for(let i=1;i<turns.length;i++){
    const t=turns[i]!,k=(t.a-a)/(t.end-p);
    const d=Math.min(t.end,s)-p,b=a+k*d;
    x+=k?(Math.cos(a)-Math.cos(b))/k:d*Math.sin(a);
    y+=k?(Math.sin(a)-Math.sin(b))/k:-d*Math.cos(a);
    a=b;p=t.end;
    if(s<=p)break;
  }
  const o=new V(x,y,0),n=new V(Math.cos(a),Math.sin(a),0),t=new V(n.y,-n.x,0);
  const normal=(az:number)=>new V(n.x*Math.cos(az),n.y*Math.cos(az),Math.sin(az));
  const point=(az:number,r=radius(s)+skin)=>normal(az).multiplyScalar(r).add(o);
  return {o,t,n,normal,point};
}

export const ports=rows(holes).map(row=>{
  const s=+row[1]!+neck,r=+row[2]!/2,h=+row[3]!,pad=+row[4]!/2,angle=+row[5]!*rad;
  const f=axis(s),out=f.normal(angle),side=f.normal(angle+Math.PI/2);
  const rim=f.point(angle,radius(s)+h);
  return {id:+row[0]!,s,r,h,pad,angle,label:row[6]!,out,side,t:f.t,rim};
});
export type Port=typeof ports[number];
export const fingerings=new Map(rows(keys).map(([key,,bits])=>[Number(key),parseInt(bits!,16)]));
export const digits=[8,11,13,16,17,18,22,20,0];
export const score=rows(notes).map(([on,off,midi,stroke,from,to,group],index)=>({
  start:(Number(on)-5040)/1000,end:(Number(off)-5040)/1000,midi:Number(midi),
  stroke:stroke!,from:Number(from),to:Number(to),group:group!,index
}));
export type Event=typeof score[number];

export const nameOf=(m:number)=>["C","D♭","D","E♭","E","F","F♯","G","A♭","A","B♭","B"][m%12]!+(Math.floor(m/12)-1);
// Spell a major second above the concert note, including B to C♯
// across the octave and F♯ to G♯.
export const writtenName=(m:number)=>["D","E♭","E","F","F♯","G","G♯","A","B♭","B","C","C♯"][m%12]!+(Math.floor((m+2)/12)-1);
export const clamp=(x:number,a=0,b=1)=>Math.min(b,Math.max(a,x));
export function lastBefore(t:number){
  for(let i=score.length-1;i>=0;i--)if(score[i]!.start<=t)return score[i];
}
export function noteAt(t:number){
  const note=lastBefore(t);
  if(note&&note.end>t)return note;
}
