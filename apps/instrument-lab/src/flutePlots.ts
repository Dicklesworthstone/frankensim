import { count, rate, raySamples, studySlot, splitWave, type Event, type Exposure, type Lens, type LivePage, type Metadata, type Take } from './fluteTrace';
import { known } from './arrivingSound';

export const el=<E extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as E;
const amber='#ffc482', mint='#72e2ca', blue='#99c4ff', fog='#abc4cf', grid='#bbdae523';
export const note=(m:number,bar:number)=>bar===16&&m===70?'A♯4':bar===42&&m===75?'E♭5':
  ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','B♭','B'][m%12]+String(Math.floor(m/12)-1);

function canvas(id:string){
  const node=el<HTMLCanvasElement>(id),w=node.clientWidth,h=node.clientHeight;
  const d=Math.min(Math.max(2,devicePixelRatio),3,Math.sqrt(4100000/Math.max(1,w*h)));
  if(node.width!==Math.round(w*d)||node.height!==Math.round(h*d)){
    node.width=Math.round(w*d);node.height=Math.round(h*d);
  }
  const c=node.getContext('2d')!;
  c.setTransform(node.width/(w||1),0,0,node.height/(h||1),0,0);
  c.lineJoin='round';
  c.clearRect(0,0,w,h);
  c.font='11px ui-monospace, monospace';c.textBaseline='middle';
  const line=(x:number,y:number,a:number,b:number,col=grid,width=1)=>{
    c.strokeStyle=col;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.stroke();
  };
  const dot=(x:number,y:number,r:number,col:string)=>{
    c.fillStyle=col;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill();
  };
  const label=(s:string,x:number,y:number,color=fog,align:CanvasTextAlign='left')=>{
    c.fillStyle=color;c.textAlign=align;c.fillText(s,x,y);
  };
  return {node,c,w,h,line,dot,label};
}
/** In place of a view whose fields for this moment are not there yet. */
export function stillArriving(){
  const {w,h,label}=canvas('physics');
  label('This moment is still arriving',w/2,h/2,fog,'center');
}
type Envelope={width:number;height:number;ready:number;shape:Path2D;blocks:Float32Array};
const envelopes=new WeakMap<AudioBuffer,Map<number,Envelope>>();
const block=256,chunk=new Float32Array(16384),edge=chunk.subarray(0,block);
// Samples never change once they are here. Keep exact extrema for complete
// blocks only, and add those that have arrived since the last drawing.
// copyFromChannel avoids materialising a channel owned by a live source.
function addBlocks(sound:AudioBuffer,ear:number,blocks:Float32Array,first:number,end:number){
  let k=2*first;
  for(let base=first*block;base<end*block;base+=chunk.length){
    sound.copyFromChannel(chunk,ear,base);
    const n=Math.min(chunk.length,end*block-base);
    for(let i=0;i<n;i+=block){
      let hi=0,lo=0;
      for(let j=i;j<i+block;j++){
        const v=chunk[j]!;
        hi=Math.max(hi,v);lo=Math.min(lo,v);
      }
      blocks[k++]=hi;blocks[k++]=lo;
    }
  }
}
export function waveform(sound:AudioBuffer,ear:number,scale:number){
  const {w,h,c}=canvas('wave');
  if(!w||!h)return;
  c.fillStyle='#95b4b9';
  const peaks=envelopes.get(sound)??new Map<number,Envelope>();
  const old=peaks.get(ear),ready=known(sound);
  if(old?.width===w&&old.height===h&&old.ready===ready){c.fill(old.shape);return;}
  const blocks=old?.blocks??new Float32Array(2*Math.floor(sound.length/block));
  addBlocks(sound,ear,blocks,old?Math.floor(old.ready/block):0,Math.floor(ready/block));
  let base=-block;
  const path=new Path2D();
  for(let j=0;j<w;j++){
    let hi=0,lo=0;
    const end=Math.ceil((j+1)*sound.length/w);
    // Leave the rest of the line empty until it arrives.
    if(end>ready)break;
    let i=Math.floor(j*sound.length/w);
    while(i<end){
      if(i%block===0&&i+block<=end){
        const k=2*(i/block);
        hi=Math.max(hi,blocks[k]!);lo=Math.min(lo,blocks[k+1]!);
        i+=block;
        continue;
      }
      // Adjacent columns can share a boundary sample. Scan exactly each edge.
      if(i>=base+block){base=i-i%block;sound.copyFromChannel(edge,ear,base);}
      const stop=Math.min(end,base+block);
      for(;i<stop;i++){
        const v=edge[i-base]!;
        hi=Math.max(hi,v);lo=Math.min(lo,v);
      }
    }
    path.rect(j,h*(.5-hi*scale/2),1,Math.max(1,h*(hi-lo)*scale/2));
  }
  c.fill(path);
  peaks.set(ear,{width:w,height:h,ready,shape:path,blocks});
  envelopes.set(sound,peaks);
}

// Two actual displacement histories, shown at one time and magnification.
export function walls(take:Take,pair:Take|undefined,index:number,vent:number){
  const {w,h,c,line,label,dot}=canvas('physics');
  if(!pair){label('Loading the other wall…',w/2,h/2,fog,'center');return;}
  const [ag,au]=take.gold?[pair,take] as const:[take,pair] as const;
  const silver='#b5daed',gold='#ffca6b';
  const left=28,width=w-48,y=h*.31,z=h*.728;
  const short=w<520,dx=width/16;
  const nm=(x:number)=>(Math.abs(x)<5e-12?0:x*1e9).toFixed(2);
  const span=Math.min(h*.13,(h-153)*.24);
  const halves=[ag.shell(index),au.shell(index)];
  const chart=(s:string,baseline:number,cap:number,margin=14)=>{
    const d=span;
    for(let k=-1;k<=1;k++)line(left,baseline+k*d,w-20,baseline+k*d,k===0?'#587486':grid);
    label(s,left,baseline-d-margin,'#f2f4f5');
    label('±'+cap+' nm',w-20,baseline-d-margin,fog,'right');
  };
  chart(short?'Tube · radial':'Tube expansion   /   lip to foot',y,3);
  chart('Cover flexure   /   '+(vent+1),z,24,24);
  const ref=left+width*take.meta.holes[vent]![0]!/take.meta.length;
  line(ref,y-span,ref,y+span,'#98c0d878');
  c.fillStyle='#e7c78216';c.fillRect(left+dx*vent,z-span,dx,span*2);
  for(let a=0;a<2;a++){
    const color=a===0?silver:gold,v=halves[a]!;
    const at=a===0?left:w*.5+6;
    const m=(a===0?ag:au).meta.metal;
    dot(at+3,17,3.4,color);
    label((a===0?'Ag':'14K')+'  '+Math.round(1000*m.blankKg)+' g'+(short?'':' blank   ·   '+(m.ringHz/1000).toFixed(1)+' kHz ring'),at+13,17,color);
    c.setLineDash(a===0?[4,4]:[]);
    c.strokeStyle=color;c.lineWidth=a===0?3:1.5;c.beginPath();
    for(let j=0;j<=32;j++)c.lineTo(left+width*j/32,y-v[j]!*1e9*span/3);
    c.stroke();c.setLineDash([]);
    c.fillStyle=color;
    for(let j=0;j<16;j++){
      const x=left+dx*(j+.5);
      c.fillRect(x+(a===0?-.35:.025)*dx,z,dx*.32,-v[33+j]!*1e9*span/24);
      if(a===0)label(String(j+1),x,z+span+11,j===vent?mint:fog,'center');
    }
    label((a===0?'Ag':'14K')+'   '+nm(v[33+vent]!)+' nm',at,z-span-8,color);
    const nearby=Math.round((ref-left)/width*32);
    label((a===0?'Ag':'14K')+'   '+nm(v[nearby]!)+' nm',at,y+span+14,color);
  }
}
export function scope(id:string,v:ArrayLike<number>,index:number,cap:number){
  const {c,w,h,line,dot}=canvas(id);
  const col=id==='jet'?amber:id==='sound'?blue:mint;
  const n=v.length;
  for(let j=1;j<8;j++)line(w*j/8,0,w*j/8,h);
  for(let j=1;j<=3;j++)line(0,j*h/4,w,j*h/4);
  if(!n)return; // samples that are still arriving
  // Only expand the plotting range on overflow. Preserve the data and
  // show the expanded scale when the usual one would hide the probe.
  let range=cap;
  for(let i=0;i<n;i++)range=Math.max(range,Math.abs(v[i]!));
  const x=(j:number)=>j*w/(n-1),y=(j:number)=>h*(.5-.46*v[j]!/range);
  c.beginPath();for(let j=0;j<n;j++)c.lineTo(x(j),y(j));
  c.strokeStyle=col;c.lineWidth=1.2;c.stroke();
  const i=Math.max(0,Math.min(n-1,index));
  line(x(i),0,x(i),h,'#ffffffa3');
  dot(x(i),y(i),2.6,'white');
  if(range>cap){
    c.fillStyle=fog;
    c.fillText('×'+(range/cap).toFixed(2)+' range',4,10);
  }
}

// Plot the two halves of the feedback law in phase space. The horizontal
// coordinate is the jet's supply fraction. The vertical coordinate comes
// from the acoustic solution, which can reverse even as the player blows.
export function feedback(f:Exposure,lens:Lens|undefined,now:number){
  const {w,h,c,line,dot}=canvas('orbit');
  if(!w)return;
  const track=lens?lens.channels[51]!:f.q;
  const fraction=(i:number)=>{
    const slot=lens?lens.control(2,i):f.height;
    const bias=lens?lens.control(4,i):f.offset;
    const eta=lens?lens.at(45,i):f.eta[i]!;
    return .5+.5*Math.tanh((eta-bias)/(.4*slot));
  };
  const x=(i:number)=>4+(w-8)*fraction(i),y=(i:number)=>h*(.5-track[i]!/.0011);
  line(w/2,0,w/2,h,grid);line(0,h/2,w,h/2,grid);
  const n=lens?Math.min(384,now+1):track.length;
  const gradient=c.createLinearGradient(0,0,w,h);
  gradient.addColorStop(0,blue);gradient.addColorStop(.6,mint);gradient.addColorStop(1,amber);
  if(f.speed){
    c.strokeStyle=gradient;c.lineWidth=1.4;c.beginPath();
    const start=lens?now-n+1:0;
    for(let i=start;i<start+n;i++)c.lineTo(x(i),y(i));
    c.stroke();
    dot(x(now),y(now),3,amber);
  }
  el('split').textContent=f.speed?Math.round(100*fraction(now))+'% above edge':'No jet';
}
// Offset in written thirty-seconds. Both endings have a turn on
// the first beat and the first ends with a half note, like the last bar.
function offsets(events:Event[]){
  const bar=events[0]?.[3];
  return bar===19||bar===20?[0,2,3,4,6,8,14,16,18,20,22,24,26,28,30].slice(0,events.length):
    events.map((_,j)=>(bar===1?2:0)+2*j);
}
export function staffIndex(events:Event[],at:number,w:number){
  const ticks=offsets(events);
  let j=ticks.length-1;
  while(j>0&&ticks[j]!>32*(at-23)/(w-32))j--;
  return j;
}
export function staff(events:Event[],time:number,selected:number){
  const {w,h,c,line,dot,label}=canvas('staff');
  const gap=Math.min(6,h/(events[0]?.[3]===47?15:12)),y=h*.60;
  const rest=Number(events[0]?.[3]===1);
  const ticks=offsets(events);
  const x=(i:number)=>23+(w-32)*((ticks[i]??0)+.8)/32;
  for(let k=-2;k<3;k++)line(0,y+k*gap,w,y+k*gap,'#7c969e75',.8);
  if(!events.length)return;
  // A G clef drawn around the second line, with the same staff spacing.
  c.save();c.translate(11,y+gap);c.scale(gap/6,gap/6);
  c.strokeStyle=fog;c.lineWidth=1.6;
  const clef=new Path2D('M-2 3 C-8 -4 4 -8 6 -2 C10 9 -8 11 -8 0 C-9 -8 5 -15 3 -22 C2 -27 -3 -23 -2 -17 L3 11 C5 19 -5 18 -5 13');
  c.stroke(clef);dot(-4,13,2,fog);c.restore();
  const base=events[0]![3];
  if(rest){
    const u=x(-1);
    line(u+4,y-8,u-2,y+8,fog,1.2);
    for(let i=0;i<2;i++){
      dot(u-i*2,y-7+i*6,1.8,fog);
      line(u-i*2,y-5+i*6,u+4-i*2,y-7+i*6,fog,1.25);
    }
  }
  const written=events.map(([, ,m])=>note(m,base));
  const positions=events.map(([, ,m],i)=>y-(7*(Math.floor(m/12)-5)+'CDEFGAB'.indexOf(written[i]![0]!)-6)*gap/2);
  const heads=new Map<number,number>();
  positions.forEach((py,j)=>{
    const [a,b,m]=events[j]!,xx=x(j);
    const active=selected===j, tone=active?amber:a<time?'#c5d3d6':'#a4bfc6';
    const whole=(base===19&&j===7)||(base===47&&j===8);
    if(active){
      c.fillStyle='#ffc58417';c.fillRect(xx-7,1,14,h-2);
      line(xx,3,xx,h-4,'#ffc58449');
    }
    for(let k=3;k<=Math.abs(py-y)/gap+.01;k++){
      const ly=y+Math.sign(py-y)*k*gap;line(xx-6,ly,xx+6,ly,tone);
    }
    const place=Math.round(py*10);
    const acc=written[j]!.slice(1,-1);
    if(heads.has(place)?heads.get(place)!==m:acc){
      c.font='12px Georgia,serif';label(acc||'♮',xx-6,py,tone,'right');
    }
    heads.set(place,m);
    c.beginPath();c.ellipse(xx,py,4,2.72,-.37,0,2*Math.PI);
    c.fillStyle=tone;c.strokeStyle=tone;c.lineWidth=1.45;
    if(whole)c.stroke();else c.fill();
    if(whole){
      const u=Math.min(1,Math.max(0,(time-a)/(b-a)));
      line(xx+8,py,w-8,py,'#7698a279');
      line(xx+8,py,xx+8+(w-16-xx)*u,py,tone,1.5);
      if(base===47){
        c.beginPath();c.arc(xx,py-5,5.4,Math.PI,2*Math.PI);c.stroke();dot(xx,py-6,1.35,tone);
      }
      line(w-5,y-2*gap,w-5,y+2*gap,tone);
      line(w-1,y-2*gap,w-1,y+2*gap,tone,2);
    }
    const beat=Math.floor(ticks[j]!/8);
    const members=ticks.map((p,i)=>Math.floor(p/8)===beat?i:-1).filter(i=>i>=0);
    const down=members.reduce((sum,i)=>sum+positions[i]!-y,0)<0;
    const side=down?-3.52:3.52;
    const end=down?Math.min(h-2,Math.max(...members.map(i=>positions[i]!))+gap*3.1)
      :Math.max(2,Math.min(...members.map(i=>positions[i]!))-gap*3.1);
    line(xx+side,py,xx+side,end,tone,1.04);
    if(!whole&&members.includes(j+1)){
      const n=(base===19||base===20)&&j===1?3:
        (base===19||base===20)&&j===5?1:2;
      for(let k=0;k<n;k++){
        const ly=end+k*(down?-3:3);
        line(xx+side,ly,x(j+1)+side,ly,tone,1.95);
      }
    }
    if((base===19||base===20)&&j===5)dot(xx+6,py-1,1,tone);
    if(active&&time>=a&&time<=b)dot(xx,h-2,1.4,amber);
  });
}
export function ladder(meta:Metadata,t:number){
  const {w,h,c,line,dot,label}=canvas('ladder');
  const x=(i:number)=>35+i*(w-46)/meta.windows.length, y=(f:number)=>h-22-(f-350)*(h-40)/640;
  for(const freq of [440,880]){
    line(32,y(freq),w-8,y(freq));label(String(freq),1,y(freq));
  }
  for(const [i,col] of [[19,amber],[95,mint],[114,blue]] as const){
    c.fillStyle=col+'22';c.fillRect(x(i),6,x(i+15)-x(i),h-24);
  }
  const pitch=meta.pitch!;
  for(let i=1;i<pitch.length;i++)if(pitch[i]!>0&&pitch[i-1]!>0)
    line(x(i-1),y(pitch[i-1]!),x(i),y(pitch[i]!),i<=65?amber:i<=110?mint:blue,1.7);
  const a=t*10;
  line(x(a),2,x(a),h-20,'#ffffff9f');
  const p=pitch[studySlot(t)]!;
  if(p)dot(x(a),y(p),3,'white');
  label('Hz',0,9);label('0 s',33,h-8);label('17.6 s',w-7,h-8,fog,'right');
  label('Rise',x(29),h-8,amber,'center');label('Fall',x(87),h-8,mint,'center');
  label('Lips',x(124),h-8,blue,'center');
}

// Keep only the latest layout of the five traces per immutable capture.
type PowerTraces={w:number;h:number;paths:Path2D[]};
const powerStats=new WeakMap<Lens|LivePage,{cap:number;mean:number[];traces?:PowerTraces}>();
export function work(lens:Lens|LivePage,i:number){
  const {w,h,c,line,label,dot}=canvas('physics');
  const names=['Into bore','From jet','Riser inertia','Radiation load','Separation'];
  const tones=[mint,amber,blue,'#d5afff','#f48a77'];
  const endY=h*.53, l=24,r=w-24;
  const live='power' in lens;
  const a=live?lens.power:lens.channels.slice(46,51);
  const length=a[0]!.length;
  if(live)i-=lens.start;
  let stats=powerStats.get(lens);
  if(!stats){
    const cap=Math.max(.0001,...a.map(v=>Math.max(...v.map(Math.abs))));
    const mean=a.map((v,k)=>v.reduce((sum,p)=>sum+p,0)*(k===0?-1:1)*1000/length);
    stats={cap,mean};
    powerStats.set(lens,stats);
  }
  const {cap}=stats;
  const mean=live?a.map((v,k)=>v[i]!*(k===0?-1:1)*1000):stats.mean;
  const y=(p:number)=>.56*endY-p/cap*.33*endY;
  const x=(j:number)=>l+(r-l)*j/(length-1);
  if(stats.traces?.w!==w||stats.traces.h!==h){
    const paths=a.map((v,k)=>{
      const path=new Path2D();
      v.forEach((p,j)=>path.lineTo(x(j),y(k===0?-p:p)));
      return path;
    });
    stats.traces={w,h,paths};
  }
  const {paths}=stats.traces;
  for(let k=0;k<=8;k++)line(x(k*(length-1)/8),endY*.2,x(k*(length-1)/8),endY*.95);
  line(l,y(0),r,y(0),'#7b9aac');
  label('Port power  ·  ±'+(1000*cap).toFixed(cap<.001?1:0)+' mW',l,23);
  label(live?'1 s':'24 ms',r,23,fog,'right');
  a.forEach((v,k)=>{
    c.lineWidth=k<2?1.6:1;c.strokeStyle=tones[k]!;c.stroke(paths[k]!);
    dot(x(i),y(k===0?-v[i]!:v[i]!),2.4,tones[k]!);
  });
  line(x(i),32,x(i),endY,'#ffffffa3');
  const span=Math.max(1,...mean.map(Math.abs));
  const z=(w+40)*.49;
  label(live?'Mean power · 8.33 ms':'Mean power',l,endY+4);label('mW',r,endY+4,fog,'right');
  line(z,endY+15,z,h-35);
  mean.forEach((p,k)=>{
    const row=endY+(.5+k)*(h-endY-54)/5+14;
    label(names[k]!,l,row,tones[k]!);
    label((p>0?'+':'')+p.toFixed(2),r,row,tones[k]!,'right');
    c.fillStyle=tones[k]!;c.fillRect(z,row-3,(w*.42-88)*p/span,6);
  });
}

// Retarded monopoles. Cache the compact Green function factors for
// a horizontal section through the instrument. Retain phase at every vent.
let kernel:ReturnType<typeof gridMap>|undefined;
const micDistance=1.524;
function gridMap(meta:Metadata){
  const width=288,height=172;
  const image=document.createElement('canvas');image.width=width;image.height=height;
  const ctx=image.getContext('2d')!,data=ctx.createImageData(width,height);
  const stations=[0,meta.length,...meta.holes.map(q=>q[0]!)];
  const radius=2.10, dx=radius/height;
  const toX=(x:number)=>(x-.23)/dx+width/2, toY=(y:number)=>height-.21/dx-y/dx;
  const amp=new Float32Array(width*height*18),delay=new Float32Array(amp.length);
  for(let k=0;k<amp.length;k++){
    const n=Math.floor(k/18),j=k%18;
    const r=dx*Math.hypot(n%width-toX(stations[j]!),Math.floor(n/width)-toY(0));
    amp[k]=r<.023?0:1.20410543*rate/(4*Math.PI*r);
    delay[k]=r*rate/343.233814;
  }
  const values=new Float32Array(width*height);
  const differences=new Float64Array(18*count);
  return {image,ctx,data,width,height,amp,delay,toX,toY,values,dx,differences};
}
function layout(w:number,h:number,width:number,height:number){
  const ruler=w>650?Math.min(226,w*.27):0;
  const z=Math.min((w-ruler)/width,(h-28)/height);
  return {z,ruler,left:(w-ruler-z*width)/2,top:(h-28-z*height)/2};
}
export function position(e:MouseEvent){
  if(!kernel)return;
  const node=el('physics');
  const {width,height}=kernel;
  const {left,top,z}=layout(node.clientWidth,node.clientHeight,width,height);
  const u=Math.floor((e.offsetX-left)/z),v=Math.floor((e.offsetY-top)/z);
  if(u>=0&&v>=0&&u<width&&v<height)return u+v*width;
}
// The two views share the same spatial samples, observation point and
// invalid-history mask. Keep the signed pressure before display mapping.
export function soundField(lens:Lens|Take,i:number,meta:Metadata,angles:number[],ear:number,isolated:number,point?:number){
  kernel??=gridMap(meta);
  const {width,height,amp,delay,toX,toY,values,dx,differences}=kernel;
  // The live packet holds filtered first differences through the image
  // time. Its spacing changes travel in samples, not the pressure gain.
  const live='rays' in lens;
  const stride=live?raySamples:count;
  const endSample=live?raySamples-1:i, spacing=live?.2:1;
  // Every unmasked ray is delayed by at least 0.023 m of travel, so
  // its upper interpolation sample fits whenever the frame does.
  const inHistory=endSample<=stride-1;
  const theta=angles[ear]!*Math.PI/180;
  const index=point??(Math.round(toX(micDistance*Math.sin(theta)))+width*Math.round(toY(micDistance*Math.cos(theta))));
  const terms=new Float64Array(18);
  let total=0,arrived=false;
  // Select once per frame. A nonnegative index matching no opening contributes nothing.
  let first=0,end=18;
  if(isolated>=0){
    first=isolated;
    end=Number.isInteger(first)&&first<18?first+1:0;
  }
  // Pixels share signed 48 kHz flow differences. Keep the full precision
  // of the subtraction until each pixel interpolates at its travel time.
  if(live){
    // Pack the short histories once, avoiding a row lookup on every ray.
    const rays=lens.rays(i);
    for(let j=first;j<end;j++)differences.set(rays[j]!,j*stride);
  }else for(let j=first;j<end;j++){
    const q=lens.channels[51+j]!,offset=j*stride;
    for(let b=1;b<count;b++)differences[offset+b]=q[b]!-q[b-1]!;
  }
  // Grey pixels have insufficient recorded history.
  for(let n=0;n<width*height;n++){
    let p=0,valid=true;
    for(let j=first;j<end;j++){
      const k=18*n+j;
      if(!amp[k])continue;
      const a=endSample-spacing*delay[k]!,b=Math.floor(a),f=a-b;
      if(b<1){valid=false;break;}
      const t=j*stride+b;
      const pressure=inHistory||b+1<stride?amp[k]!*((1-f)*differences[t]!+f*differences[t+1]!):NaN;
      p+=pressure;
      if(n===index)terms[j]=pressure;
    }
    if(n===index){total=p;arrived=valid;}
    values[n]=valid?p:NaN;
  }
  return {values,width,height,dx,originX:toX(0),originY:toY(0),terms,total,arrived,index,isolated,ear,angles,point};
}
export type Radiation=ReturnType<typeof soundField>;
export function radiation(field:Radiation,meta:Metadata){
  const {image,ctx,data,toX,toY}=kernel!;
  const {width,height,values,terms,total,arrived,index,isolated,ear,angles,point}=field;
  const {c,w,h,line,label,dot}=canvas('physics');
  for(let n=0;n<values.length;n++){
    const p=values[n]!,valid=Number.isFinite(p);
    const u=valid?Math.min(1,Math.sqrt(Math.abs(p)/.6)):0;
    const t=n*4;
    data.data[t]=valid?10+(p<0?24:245)*u:44;
    data.data[t+1]=valid?25+(p<0?146:149)*u:49;
    data.data[t+2]=valid?39+(p<0?216:30)*u:51;
    data.data[t+3]=255;
  }
  ctx.putImageData(data,0,0);
  const {z,ruler,left,top}=layout(w,h,width,height);
  const x=(a:number)=>left+z*toX(a),y=(b:number)=>top+z*toY(b);
  c.drawImage(image,left,top,width*z,height*z);
  line(x(-.05),y(0),x(meta.length),y(0),'#0b1319',9);
  line(x(-.05),y(0),x(meta.length),y(0),'#fcf0d1',5);
  meta.holes.forEach((p,k)=>dot(x(p[0]!),y(0),k===isolated-2?4:1.6,'#254b59'));
  for(const a of meta.mics.slice(0,3).flatMap(m=>m.angles)){
    const theta=a*Math.PI/180, xx=x(micDistance*Math.sin(theta)),yy=y(micDistance*Math.cos(theta));
    line(x(0),y(0),xx,yy,'#ffffff46');
    dot(xx,yy,angles.includes(a)?6:4,angles.includes(a)?amber:'white');
    const side=meta.mics[0]!.angles.indexOf(a);
    label(side<0?a+'°':side?'R':'L',xx+(side<0?0:side?6:-6),yy-19,'white','center');
  }
  const px=left+z*(index%width+.5),py=top+z*(Math.floor(index/width)+.5);
  c.lineWidth=1.4;c.strokeStyle='white';
  c.beginPath();c.arc(px,py,9,0,Math.PI*2);c.stroke();
  line(px-14,py,px+14,py,'white');line(px,py-14,px,py+14,'white');
  const p=arrived?Math.round(total*1000)+' mPa':'Before capture';
  c.fillStyle='#07131ada';c.fillRect(6,6,128,23);
  label(isolated<0?'18 openings':isolated===0?'Mouth only':'Vent '+(isolated-1),16,18,'white');
  if(!ruler){
    c.fillStyle='#07131ada';
    c.fillRect(w-117,6,111,23);
    label(p,w-14,18,'white','right');
    return;
  }
  const l=w-ruler+12,r=w-12,axis=l+39+(r-l-83)/2;
  c.fillStyle='#091722';c.fillRect(w-ruler,0,ruler,h-31);
  label(point===undefined?'At '+angles[ear]+'°':'At crosshair',l,18,mint);
  label('mPa',r,18,blue,'right');
  const row=(h-105)/18,half=(r-l-83)/2;
  line(axis,34,axis,h-73);
  const peak=Math.max(.1,...terms.map(Math.abs));
  terms.forEach((value,j)=>{
    const yy=34+(j+.5)*row;
    const tint=value>0?amber:blue;
    label(j===0?'Lips':j===1?'Foot':String(j-1),l,yy,j<2?mint:fog);
    if(!arrived)return;
    c.fillStyle=tint;
    c.fillRect(axis,yy-2.5,half*value/peak,5);
    label(String(Math.round(1000*value)),r,yy,value===0?fog:tint,'right');
  });
  line(l,h-69,r,h-69);
  label('Sum',l,h-50);label(p,r,h-50,amber,'right');
}

// Short-time Fourier transform of the listener's decoded pressure.
// One reusable plan and scratch buffer. Slide in two new time columns
// per display frame at 60 Hz, keeping all 120 Hann windows per second.
const N=2048,W=362,H=288;
const reverse=new Uint16Array(N),hann=new Float64Array(N);
const cos=new Float64Array(N/2),sin=new Float64Array(N/2);
const input=new Float32Array(N),x=new Float64Array(N),y=new Float64Array(N);
const amplitudes=new Float64Array(N/2);
for(let i=0;i<N;i++){
  reverse[i]=(reverse[i>>1]!>>1)|((i&1)*(N>>1));
  hann[i]=(1-Math.cos(2*Math.PI*i/N))*.5;
  if(i<N/2){cos[i]=Math.cos(2*Math.PI*i/N);sin[i]=-Math.sin(2*Math.PI*i/N);}
}
function transform(sound:AudioBuffer,ear:number,centre:number,binCount=amplitudes.length){
  const start=centre-N/2;
  if(start<0||start+N>sound.length)input.fill(0);
  if(start<sound.length&&start+N>0)
    sound.copyFromChannel(start<0?input.subarray(-start):input,ear,Math.max(start,0));
  // Bit reversal puts the two input halves in adjacent pairs for stage 2.
  const r0=cos[0]!,s0=sin[0]!;
  for(let i=0;i<N/2;i++){
    const j=i+N/2,p=reverse[i]!;
    const a=input[i]!*hann[i]!,b=input[j]!*hann[j]!;
    const re=b*r0-0*s0,im=b*s0+0*r0;
    x[p+1]=a-re;y[p+1]=0-im;x[p]=a+re;y[p]=0+im;
  }
  for(let n=4;n<=N;n*=2){
    // Bin b uses only j = b mod (n/2) here. Later strides are multiples of n/2.
    const limit=Math.min(n/2,binCount);
    for(let j=0;j<limit;j++){
      const k=j*N/n,r=cos[k]!,s=sin[k]!;
      for(let p=j;p<N;p+=n){
        const q=p+n/2, re=x[q]!*r-y[q]!*s, im=x[q]!*s+y[q]!*r;
        x[q]=x[p]!-re;y[q]=y[p]!-im;x[p]=x[p]!+re;y[p]=y[p]!+im;
      }
    }
  }
  for(let i=0;i<binCount;i++)amplitudes[i]=Math.sqrt(x[i]!**2+y[i]!**2)*4/N;
  return amplitudes;
}
const freq=(row:number)=>160*40**(1-row/H);
const bins=Float64Array.from({length:H},(_,j)=>freq(j)*N/48000);
// Highest row plus its upper interpolation neighbor. The peak uses all bins.
const plotBinCount=Math.floor(bins[0]!)+2;
const image=document.createElement('canvas');
image.width=W;image.height=H;
const ctx=image.getContext('2d')!,pixels=ctx.createImageData(W,H);
let cached: {source:WeakRef<AudioBuffer>;ear:number;base:number}|undefined;
export function spectrum(sound:AudioBuffer,ear:number,s:number,hover:number){
  const {c,w,h,line,label}=canvas('physics');
  const base=Math.floor(s*120);
  // A column needs its whole window. Leave out those that have not arrived,
  // and do not keep a picture that lacks some.
  const ready=known(sound);
  const valid=ready===sound.length?W:Math.max(0,Math.min(W,Math.floor((ready-N/2)/400)-base+181));
  const delta=valid===W&&cached?.source.deref()===sound&&cached.ear===ear?base-cached.base:W;
  if(delta!==0){
    const retained=Math.max(0,W-Math.abs(delta));
    if(retained)ctx.drawImage(image,Math.max(0,delta),0,retained,H,Math.max(0,-delta),0,retained,H);
    const left=delta>0?retained:0;
    if(valid<W)pixels.data.fill(0);
    for(let j=left;j<Math.min(valid,left+W-retained);j++){
      const a=transform(sound,ear,(base+j-180)*400,plotBinCount);
      for(let y=0;y<H;y++){
        const k=bins[y]!,z=Math.floor(k);
        const amp=a[z]!+(k-z)*(a[z+1]!-a[z]!);
        const p=4*(W*y+j);
        // Below −77.07 dB even after adding 1e-7, the color clamps to u=0.
        if(amp<.00014){
          pixels.data[p]=7;
          pixels.data[p+1]=16;
          pixels.data[p+2]=31;
        }else{
          const u=Math.min(1,Math.max(0,(20*Math.log10(amp+1e-7)+77)/67));
          pixels.data[p]=7+248*u**3;
          pixels.data[p+1]=16+238*u;
          pixels.data[p+2]=31+130*Math.sin(Math.PI*u);
        }
        pixels.data[p+3]=255;
      }
    }
    ctx.putImageData(pixels,0,0,left,0,W-retained,H);
    cached=valid===W?{source:new WeakRef(sound),ear,base}:undefined;
  }
  c.drawImage(image,s*120-base,0,360,H,42,26,w-56,h-60);
  // Clear of the line that marks now, which stands in the middle.
  if(valid<W)label('Still arriving',42+(w-56)*Math.max(.75,(1+valid/W)/2),h/2,fog,'center');
  for(const f of [200,400,800,1600,3200,6400]){
    const y=26+(h-60)*(1-Math.log(f/160)/Math.log(40));
    line(42,y,w-14,y);label(String(f),4,y);
  }
  const x=w/2+14;
  line(x,26,x,h-34,'#ffffffe0');
  const a=transform(sound,ear,Math.round(s*48000));
  let peak=0;
  for(let i=1;i<a.length;i++)if(a[i]!>a[peak]!)peak=i;
  label('Hz',8,11);
  if(ready===sound.length||s*rate+N/2<ready)
    label(a[peak]?'Peak '+Math.round(peak*48000/2048)+' Hz':'Silence',w-18,12,amber,'right');
  if(hover>=26&&hover<h-34){
    line(42,hover,w-14,hover,amber);
    label(Math.round(freq((hover-26)*H/(h-60)))+' Hz',52,hover-8,amber);
  }
  label('−1.5 s',42,h-24);label('Now',x,h-24,amber,'center');label('+1.5 s',w-14,h-24,fog,'right');
}

const paths=new WeakMap<Lens|LivePage,{maps:HTMLCanvasElement[];peak:number}>();
function waveMaps(lens:Lens|LivePage,z:number){
  const old=paths.get(lens);
  if(old)return old;
  const live='waves' in lens;
  const height=live?lens.waves[0]!.length/33:count;
  const map=()=>Object.assign(document.createElement('canvas'),{width:33,height});
  const maps=[map(),map()];
  const fields=live?lens.waves:maps.map(()=>new Float32Array(33*count));
  let peak=1;
  if(live){
    for(const field of fields)for(const p of field)peak=Math.max(peak,p);
  }else for(let t=0;t<count;t++)for(let i=0;i<=32;i++){
    const [r,l]=splitWave(lens.at(i,t),lens.at(71+i,t),z);
    fields[0]![33*t+i]=r;fields[1]![33*t+i]=l;
    peak=Math.max(peak,Math.abs(r),Math.abs(l));
  }
  maps.forEach((map,k)=>{
    const ctx=map.getContext('2d')!,pix=ctx.createImageData(33,height);
    const field=fields[k]!;
    for(let i=0;i<field.length;i++){
      const p=field[i]!,a=Math.sqrt(Math.abs(p)/peak),j=4*i;
      const warm=live?k===0:p>0;
      pix.data[j]=10+(warm?245:41)*a;
      pix.data[j+1]=24+(warm?141:163)*a;
      pix.data[j+2]=37+(warm?40:217)*a;
      pix.data[j+3]=255;
    }
    ctx.putImageData(pix,0,0);
  });
  const entry={maps,peak};
  paths.set(lens,entry);
  return entry;
}

export function travelling(m:Metadata,f:Exposure,lens:Lens|Take,t:number,station:number,gold:boolean){
  const {w,h,c,line,dot,label}=canvas('physics');
  const z=Math.sqrt(m.gas[0]!*m.gas[1]!);
  const live='timeline' in lens;
  const page=live?lens.timeline(t):lens;
  const row='start' in page?t-page.start:t;
  const {maps,peak}=waveMaps(page,z);
  const pressure=(i:number)=>live?f.wave[4*i]!:lens.at(i,t);
  const speed=(i:number)=>live?lens.velocity(t,i):lens.at(71+i,t);
  const left=26,right=w-26,bw=right-left,small=w<520;
  const x=(k:number)=>left+bw*k/32;
  const p=pressure(station),v=speed(station),parts=splitWave(p,v,z);
  const y=h*.225,H=Math.min(35,h*.076,Math.max(10,y-53));
  const axis=x(station);
  const mm=(k:number)=>Math.round(k*m.length*1000/32);
  const val=(v:number)=>(v>0?'+':'')+Math.round(v)+' Pa';
  const palette=gold?['#82511b','#ffe9a5','#ce8024','#fff2aa']:['#506470','#f1fbff','#8aaab4','#cedde4'];
  const rim=c.createLinearGradient(0,y-H-15,0,y+H+5);
  palette.forEach((s,i)=>rim.addColorStop(i/3,s));
  label(small?'PRESSURE':'INSIDE THE BORE',left,19,mint);
  label(mm(station)+' mm   '+val(p)+'   '+v.toFixed(2)+' m/s',right,19,'#fff','right');
  // Longitudinal section, exaggerated transverse scale. Signed flow
  // arrows use the actual local particle velocity. No motion at rest.
  for(let i=0;i<32;i++){
    const a=pressure(i),b=pressure(i+1);
    const level=(a+b)/2;
    const alpha=Math.min(1,Math.sqrt(Math.abs(level)/(peak*2)));
    c.fillStyle=level>=0?'rgba(255,147,46,'+alpha+')':'rgba(37,185,250,'+alpha+')';
    c.fillRect(x(i),y-H,x(i+1)-x(i)+.5,H*2);
  }
  c.fillStyle=rim;
  c.fillRect(left,y-H-3,bw,3);c.fillRect(left,y+H,bw,3);
  for(let i=0;i<=32;i+=small?2:1){
    const velocity=speed(i),size=Math.min(bw/40,Math.abs(velocity)*12);
    if(size<1)continue;
    const dx=Math.sign(velocity)*size/2;
    line(x(i)-dx,y,x(i)+dx,y,'#ffffffbd',1.5);
    for(const a of [-1,1])line(x(i)+dx,y,x(i)+dx*.35,y+a*Math.min(3,size*.32),'#ffffffcf',1.4);
  }
  m.holes.forEach(([pos,r],i)=>{
    const xx=left+pos!*bw/m.length,rad=r!*bw/m.length,open=f.keys[i]!;
    const bottom=y-H+1;
    c.fillStyle='#0c1c27';c.fillRect(xx-rad,bottom-11,2*rad,12);
    c.fillStyle=rim;
    for(const j of [-1,1])c.fillRect(xx+j*rad-1,bottom-10,2,10);
    c.fillRect(xx-rad-1,bottom-14-open*10,2*rad+2,4);
    if(open>.1)dot(xx,bottom-10-open*4,1.7,mint);
  });
  const start=Math.max(h*.37,y+H+29), band=(h-start-43)/2;
  for(const k of [0,1]){
    const at=start+k*(band+23),pos=at+band*row/(maps[k]!.height-1);
    label(k?'←  To the lips':'To the foot  →',left,at-12,k?mint:amber);
    label('waves' in page?Math.round(page.waves[k]![row*33+station]!)+' Pa RMS':val(parts[k]!),right,at-12,'white','right');
    c.drawImage(maps[k]!,left-bw/64,at,bw*33/32,band);
    line(left-bw/64,pos,right+bw/64,pos,'#ffffffe0',1.25);
    line(axis,at,axis,at+band,'#ffffff82');
    dot(axis,pos,3.5,'#fff');dot(axis,pos,2,'#113141');
  }
  line(axis,37,axis,y+H+8,'#ffffffae');
  dot(axis,y,3,'white');
  label('0',left,h-8);label(mm(32)+' mm',right,h-8,fog,'right');
  if(!small)label((live?'Time ↓  1 s    ·    RMS 0 – ':'Time ↓  0 – 24 ms    ·    Scale ±')+Math.ceil(peak)+' Pa',w/2,h-8,fog,'center');
}

export function wavePoint(w:number,h:number,x:number,y:number){
  const station=Math.max(0,Math.min(32,Math.round((x-26)*32/(w-52))));
  const y0=h*.225,H=Math.min(35,h*.076,Math.max(10,y0-53));
  const start=Math.max(.37*h,y0+H+29), band=(h-start-43)/2;
  const rel=y-start-(y>=start+band+23?band+23:0);
  return {station,step:rel<0||rel>band?null:Math.round(rel*(count-1)/band)};
}

export function playerRoll(take:Take,s:number,lo:number,hi:number,n:number){
  const {w,h,c,line,label,dot}=canvas('physics');
  const {meta:m,breath}=take,notes=m.notes;
  const wide=w>560,l=wide?40:17,r=w-l;
  const first=notes[lo]![0]/1000,last=hi<notes.length?notes[hi]![0]/1000:notes[hi-1]![1]/1000;
  const x=(t:number)=>l+(t-first)*(r-l)/(last-first);
  const begin=Math.floor(first*120),end=Math.ceil(last*120);
  const now=Math.min(m.frames-1,Math.floor(s*120));
  const at=(i:number,k:number)=>breath[i*5+k]!;
  const marks=m.articulation;
  const base=h*.385,top=marks?54:40,y=(midi:number)=>base-(midi-61)*(base-top)/33;
  const cx=Math.min(r,Math.max(l,x(s)));
  const values=Number.isNaN(at(now,0))?'Still arriving':at(now,4)>.05?'Drawing '+at(now,4).toFixed(1)+' L/s':
    at(now,0)>0?'Blowing '+Math.round(at(now,3)*1000)+' mL/s':'Air off';
  const current=notes[n],stroke=current&&s*1000>=current[0]&&s*1000<current[1]?marks?.[n]:undefined;
  const touch=stroke==='-'?'LEGATO':stroke==='d'?'BRUSH':stroke==='s'?'LIFT':stroke==='t'?'TONGUE':'THE LINE';
  label(wide?'BAR '+notes[lo]![3]+'  ·  '+touch:touch,l,18,mint);
  label(values,r,18,'#fff','right');
  // Use the player's actual slurs, including continuations from another
  // bar. The pressure plot below stays independent of these score marks.
  if(marks)for(let i=lo;i<hi;){
    const first=i++;
    while(i<hi&&marks[i]==='-')i++;
    if(i===first+1&&marks[first]!=='-'&&marks[i]!=='-')continue;
    const centre=(j:number)=>x((notes[j]![0]+notes[j]![1])/2000);
    const a=marks[first]==='-'?l:centre(first),b=marks[i]==='-'?r:centre(i-1);
    c.beginPath();c.moveTo(a,39);c.quadraticCurveTo((a+b)/2,24,b,39);
    c.strokeStyle=stroke&&n>=first&&n<i?'#fff':blue;c.lineWidth=1.7;c.stroke();
  }
  // The two colours simply divide at D5. No second audio voice.
  for(const k of [62,69,74,81,86,93]){
    line(l,y(k),r,y(k));
    if(wide)label(note(k,1),l-6,y(k),fog,'right');
  }
  for(let i=lo;i<hi;i++){
    const [a,b,k,bar]=notes[i]!;
    const A=x(a/1000),B=x(b/1000),col=k>=74?amber:mint;
    const sounding=n===i&&s*1000>=a&&s*1000<b;
    if(i+1<hi&&marks?.[i+1]==='-')line(B-1,y(k),B+1,y(notes[i+1]![2]),'#c5dfed73',1.2);
    if(sounding){c.fillStyle=col+'12';c.fillRect(A,top-10,B-A,h-top-16);}
    line(A,y(k),B-1,y(k),sounding?'#fff':col,sounding?5:3);
    dot(A,y(k),sounding?3.8:2.3,col);
    if(wide&&B-A>31)label(note(k,bar),(A+B)/2,y(k)-10,sounding?'white':col,'center');
  }
  const middle=h*.49,bottom=h*.68,foot=h-23;
  const curve=(field:number,peak:number,a:number,b:number,color:string)=>{
    const Y=(i:number)=>b-at(i,field)/peak*(b-a);
    c.beginPath();
    // Lift the pen over a part that is still arriving.
    let whole=true,down=false;
    for(let i=begin;i<end;i++){
      const v=Y(i),there=!Number.isNaN(v);
      if(there){if(down)c.lineTo(x(i/120),v);else c.moveTo(x(i/120),v);}
      down=there;whole&&=there;
    }
    c.strokeStyle=color;c.lineWidth=1.7;c.stroke();
    if(whole&&(field===0||field===4)){
      c.lineTo(r,b);c.lineTo(l,b);c.closePath();c.fillStyle=color+'1b';c.fill();
    }
    if(now>=begin&&now<end)dot(cx,Y(now),2.6,color);
  };
  label('Mouth pressure',l,middle-10,amber);
  if(!Number.isNaN(at(now,0)))label(Math.round(at(now,0))+' Pa',r,middle-10,amber,'right');
  line(l,bottom,r,bottom);line(l,middle,r,middle);
  curve(0,1700,middle,bottom,amber);curve(4,16,middle,bottom,mint);
  const low=bottom+(wide?28:20);
  label('Lip reach',l,low-9,blue);
  if(!Number.isNaN(at(now,1)))label(at(now,1).toFixed(2)+' mm',r,low-9,blue,'right');
  line(l,foot,r,foot);line(l,low,r,low);
  curve(1,10,low,foot,blue);
  for(let k=0;k<=4;k++){
    const u=l+(r-l)*k/4;
    line(u,middle,u,bottom);line(u,low,u,foot);
    label('+'+((last-first)*k/4).toFixed(2)+'s',u,h-11,fog,k===0?'left':k===4?'right':'center');
  }
  line(cx,top-11,cx,foot,'#f9f6e9c9',1.25);
}
