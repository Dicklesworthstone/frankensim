// Keep the pressure, plotted loads and edge crossings at 48 kHz.
// Under way, draw at the last 1/240 s boundary. At rest, reconstruct
// even the 1-sample steps from short, exact physical checkpoints.
import {INTERVAL,STRIDE,SECTION,STUDIO,HALL,CAPACITY,FINGERS,TIP} from "./guitar-engine.js";
export const PERIOD=200;
const SHORT=1600;
const channels=[0,1,2,3,4,STUDIO,HALL,FINGERS+2*TIP+7];
for(let s=0;s<CAPACITY;s++)for(const j of [2,5,6,8,9])channels.push(22+s*10+j);
const pack=Int16Array.from({length:STRIDE},(_,i)=>channels.indexOf(i));
export const width=channels.length;
// One live packet holds 512 of the same full-rate traces followed by
// the complete row and string section at the last sample of the packet.
export const PACKET=512, ROW_AT=PACKET*width, SECTION_AT=ROW_AT+STRIDE;
const capture=t=>(PERIOD-t%PERIOD)%PERIOD;

export function copyTraces(traces,at,row,start,n){
  for(let i=0;i<n;i++){
    const base=(at+i)*width,source=(start+i)*STRIDE;
    for(let j=0;j<width;j++)traces[base+j]=row[source+channels[j]];
  }
}

export function traceAt(traces,t,ch){
  const i=pack[ch];
  return i>=0?traces[t*width+i]:NaN;
}

export function solvePage(bank,length){
  const count=Math.ceil(length/PERIOD),size=bank.state.length;
  const start=bank.sample;
  const checkpoints=new Float64Array(Math.ceil(length/SHORT)*size);
  const traces=new Float32Array(length*width);
  const points=new Float32Array(count*STRIDE);
  const sections=new Float32Array(count*SECTION);
  const copy=(t,row,n,k)=>{
    const at=t-start;
    copyTraces(traces,at,row,0,n);
    if(k>=0&&k<n){
      const frame=(at+k)/PERIOD;
      points.set(row.subarray(k*STRIDE,(k+1)*STRIDE),frame*STRIDE);
      sections.set(bank.section,frame*SECTION);
    }
  };
  for(let i=0;i<length;i+=SHORT){
    if(!bank.b.box_checkpoint(false))throw Error("Cannot save frame");
    checkpoints.set(bank.state,(i/SHORT)*size);
    bank.solve(Math.min(SHORT,length-i),copy,capture);
  }
  return {checkpoints,traces,points,sections,length};
}

export function at(page,t,ch){
  return traceAt(page.traces,t%INTERVAL,ch);
}

export function moment(bank,page,t,moving){
  const local=t%INTERVAL;
  const frame=Math.floor(local/PERIOD);
  if(moving||local%PERIOD===0){
    return {sample:t-local+frame*PERIOD,
      row:page.points.subarray(frame*STRIDE,(frame+1)*STRIDE),
      section:page.sections.subarray(frame*SECTION,(frame+1)*SECTION)};
  }
  if(page.last?.sample===t)return page.last;
  const i=Math.floor(local/SHORT),n=bank.state.length;
  bank.seek(t-local+i*SHORT,page.checkpoints.subarray(i*n,i*n+n));
  let row;
  bank.solve(t-bank.sample+1,(from,data,count,k)=>{
    if(k>=0&&k<count)row=data.slice(k*STRIDE,(k+1)*STRIDE);
  },from=>t-from);
  return page.last={sample:t,row,section:bank.section.slice()};
}
