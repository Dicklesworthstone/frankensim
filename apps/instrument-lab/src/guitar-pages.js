// Keep the pressure, plotted loads and edge crossings at 48 kHz.
// Under way, draw at the last 1/240 s boundary. At rest, reconstruct
// even the 1-sample steps from short, exact physical checkpoints.
import {RATE,INTERVAL,STRIDE,SECTION,STUDIO,HALL,CAPACITY,FINGERS,TIP,onset} from "./guitar-engine.js";
export const PERIOD=200;
const SHORT=1600;
const channels=[0,1,2,3,4,STUDIO,HALL,FINGERS+2*TIP+7];
const FORCE=2,REACTION=5,POWER=8,ESCAPE=9;
const prefix=channels.length,probes=[FORCE,REACTION,REACTION+1,POWER,ESCAPE];
for(let s=0;s<CAPACITY;s++)for(const j of probes)channels.push(22+s*10+j);
// Three derived loads follow the probe channels in both the worklet
// packet and the score cache. A nail can load and escape between frames.
const LOAD=STRIDE;
const pack=Int16Array.from({length:STRIDE+3},(_,i)=>i<LOAD?channels.indexOf(i):channels.length+i-LOAD);
export const width=channels.length+3;
// One live packet holds 512 of the same full-rate traces followed by
// the complete row and string section at the last sample of the packet.
export const PACKET=512, ROW_AT=PACKET*width, SECTION_AT=ROW_AT+STRIDE;
const capture=t=>(PERIOD-t%PERIOD)%PERIOD;

export function copyTraces(traces,at,row,start,n){
  for(let i=0;i<n;i++){
    const base=(at+i)*width,source=(start+i)*STRIDE;
    for(let j=0;j<prefix;j++)traces[base+j]=row[source+channels[j]];
    let left=0,right=0;
    // Each long finger has two flexors. The thumb has only the long one.
    let wrist=row[source+FINGERS+5*TIP+3];
    for(let d=1;d<=4;d++){
      const k=source+FINGERS+d*TIP;
      left+=row[k+7];
      wrist+=row[k+5*TIP+3]+row[k+5*TIP+4];
    }
    // Pack each string while its contact force is in hand for the total.
    for(let s=0;s<CAPACITY;s++){
      const k=source+22+10*s,p=base+prefix+probes.length*s;
      const force=row[k+FORCE];
      right+=force;
      traces[p]=force;
      traces[p+1]=row[k+REACTION];
      traces[p+2]=row[k+REACTION+1];
      traces[p+3]=row[k+POWER];
      traces[p+4]=row[k+ESCAPE];
    }
    traces[base+channels.length]=left;
    traces[base+channels.length+1]=wrist;
    traces[base+channels.length+2]=right;
  }
}

export function traceAt(traces,t,ch){
  const i=pack[ch];
  return i>=0?traces[t*width+i]:NaN;
}

// Each point is the maximum simultaneous load in one millisecond.
// Keep the most recent sample at the right edge. Never read ahead of
// playback or fill a missing packet with a fictitious zero.
export function contactHistory(at,t,traceSpan){
  const ms=RATE/1000,bins=160;
  const curves=[new Float32Array(bins),new Float32Array(bins),new Float32Array(bins)];
  if(!Number.isInteger(t))traceSpan=undefined;
  let span;
  for(let k=0;k<bins;k++){
    const last=t-(bins-1-k)*ms;
    let left=-Infinity,wrist=-Infinity,right=-Infinity;
    for(let j=last-ms+1;j<=last;){
      // Resolve each page or stamped packet once, even when a bin
      // straddles its edge. Leave gaps and preroll to the sample reader.
      if(traceSpan&&(!span||j>=span.end))span=traceSpan(j);
      if(span?.traces){
        const data=span.traces,end=Math.min(last+1,span.end);
        for(let p=(j-span.origin)*width+pack[LOAD];j<end;j++,p+=width){
          left=Math.max(left,data[p]);
          wrist=Math.max(wrist,data[p+1]);
          right=Math.max(right,data[p+2]);
        }
      }else for(;j<=last;j++){
        left=Math.max(left,at(j,LOAD));
        wrist=Math.max(wrist,at(j,LOAD+1));
        right=Math.max(right,at(j,LOAD+2));
      }
    }
    curves[0][k]=left;curves[1][k]=wrist;curves[2][k]=right;
  }
  return curves;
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

// A score mark can follow the actual escape. Find the loaded sample of
// this stroke, even across a page boundary. On a pull-off the outgoing
// finger does the work, not the one that stays on the lower fret.
export async function peakTouch(bank,request,player,i){
  const e=player.events[i],[t,s]=e,slur=e[10];
  const stop=slur<0?player.events.findLast(q=>q[1]===s&&q[0]<t):e;
  const digit=slur?player.seats[stop[9]][4]:5+e[6];
  const channel=slur?FINGERS+TIP*digit+7:24+s*10;
  const touch={sample:t,digit,load:0,first:Infinity};
  const end=Math.min(player.samples,slur<0?t:t+480);
  // Keep the same per-sample loads for inspection. A pull-off may
  // finish between any two of the coarser display checkpoints.
  const start=onset(e);
  touch.start=start;
  touch.curve=new Float32Array(end-start);
  function record(j,load){
    if(load>0&&touch.first===Infinity)touch.first=j;
    touch.curve[j-start]=load;
    if(load>touch.load){touch.load=load;touch.sample=j;}
  }
  for(let from=onset(e);from<end;){
    const index=Math.floor(from/INTERVAL);
    const page=await request(index);
    if(!page)return null;
    const until=Math.min(end,(index+1)*INTERVAL);
    if(!slur){
      // Wire reaction includes both pulp and nail. Ignore a later plant.
      for(let j=from;j<until;j++){
        if(at(page,j,31+s*10)===1)return {...touch,escape:j};
        record(j,at(page,j,channel));
      }
    }else{
      // The full-rate per-finger loads live in the physical replay.
      const k=Math.floor(from%INTERVAL/SHORT),n=bank.state.length;
      bank.seek(index*INTERVAL+k*SHORT,page.checkpoints.subarray(k*n,k*n+n));
      bank.solve(until-bank.sample,(start,row,count)=>{
        for(let j=Math.max(0,from-start);j<count;j++){
          record(start+j,row[j*STRIDE+channel]);
        }
      });
    }
    from=until;
  }
  return touch;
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
