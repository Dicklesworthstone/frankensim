import {clamp,keyName,nearest,RATE,slide,type Blow,type Frame,type Model,type Note,type Page} from "./steinwayTrace";
import {FULL_SCALE,type Recital} from "./steinwayAudio";
import type {Display,Stage} from "./steinwayStage";
import {handName,padBearing} from "./steinwayContacts";

export function initial():Display{
  return {lens:"grand",layer:"skin",mode:-1,mesh:false,open:false,zoom:false,gain:3500,wire:18,probe:"force"};
}

export const byId=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
export function write(id:string,value:string){
  const el=byId(id);if(el.textContent!==value)el.textContent=value;
}
const honey="#edc28a",ice="#91d7d5",lilac="#bda5f0",ivory="#fff7e6",muted="#97a8ae";
const palette=[honey,ice,lilac];
function surface(id:string) {
  const canvas=byId<HTMLCanvasElement>(id);
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2);
  const c=canvas.getContext("2d")!;
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);
  c.font="11px ui-monospace,monospace";c.textAlign="left";
  return {c,w,h};
}
function rule(c:CanvasRenderingContext2D,x:number,y:number,u:number,v:number,color:string,width=1){
  c.strokeStyle=color;c.lineWidth=width;
  c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
}
const fmt=(n:number,k=2)=>n.toFixed(k);
const peak=(v:ArrayLike<number>)=>{
  let value=0;
  for(let i=0;i<v.length;i++)value=Math.max(value,Math.abs(v[i]!));
  return value;
};
export const clock=(sample:number)=>{
  const t=Math.floor(sample/RATE);
  return Math.floor(t/60)+":"+String(t%60).padStart(2,"0");
};
let overview:Model|undefined,waveMax=1,waveWidth=0,levels:number[]=[];
export function waveform(rec:Recital,sample:number){
  const {c,w,h}=surface("wave"),model=rec.model,at=sample/rec.end*w;
  if(overview!==model || w!==waveWidth){
    const env=model.envelope;
    overview=model;waveMax=peak(env)||1;waveWidth=w;
    levels=Array.from({length:Math.ceil(w/3)},(_,i)=>{
      const a=i*3*env.length/w,b=(i+1)*3*env.length/w;
      return Math.sqrt(peak(env.subarray(Math.floor(a),Math.ceil(b)))/waveMax);
    });
  }
  if(rec.loop){
    c.fillStyle="#c1974736";c.fillRect(rec.loop.from/rec.end*w,0,(rec.loop.to-rec.loop.from)/rec.end*w,h);
  }
  levels.forEach((a,j)=>{
    c.fillStyle=j*3<=at?honey:"#667579";
    const r=Math.max(.03,a)*h*.47;
    c.fillRect(j*3,h/2-r,2,2*r);
  });
  rule(c,at,1,at,h-1,ivory,2);
}

const past=2.3*RATE,future=3.7*RATE;
let rectangles:{x:number;y:number;len:number;note:Note}[]=[];
export function choose(e:MouseEvent){
  const {offsetX:x,offsetY:y}=e;
  let winner:Note|undefined,best=12;
  for(const r of rectangles){
    const d=Math.hypot(Math.max(0,r.x-x,x-r.x-r.len),y-r.y);
    if(d<best){winner=r.note;best=d;}
  }
  return winner;
}
export function score(rec:Recital,frame:Pick<Frame,"sample"|"note">){
  const {c,w,h}=surface("roll"),t=frame.sample;
  const span=past+future,start=t-past,px=w/span;
  const x=(s:number)=>(s-start)*px,y=(key:number)=>14+(108-key)*(h-29)/88;
  for(let i=24;i<108;i+=12)rule(c,0,y(i),w,y(i),"#202d33");
  for(const [bar,when] of rec.model.bars)if(when>=start&&when<=t+future){
    const a=x(when);
    rule(c,a,14,a,h,"#3a494d");
    c.fillStyle=muted;c.fillText(bar?String(bar):"Pickup",a+4,12);
  }
  const notes=rec.model.ordered;
  rectangles=[];
  for(let i=nearest(notes,start-10*RATE);i<notes.length;i++){
    const n=notes[i]!;
    if(n.launch>t+future)break;
    if(n.off<start)continue;
    const length=Math.max(3,(n.off-n.launch)*px);
    rectangles.push({note:n,x:x(n.launch),y:y(n.key),len:length});
    c.fillStyle=n===frame.note?ivory:n.digit<0?ice:honey;
    c.globalAlpha=n===frame.note||n.launch<=t&&t<n.off?1:.45+.33*Math.min(1,n.speed/4.5);
    const r=n===frame.note?2.3:1.4;
    c.fillRect(x(n.launch),y(n.key)-r,length,2*r);
  }
  c.globalAlpha=1;
  const now=x(t);rule(c,now,0,now,h,ivory);
  c.fillStyle=lilac;
  for(let a=0;a<w;a+=3){
    const s=Math.floor(start+a/px);
    if(s<0||s>=rec.end)continue;
    const p=rec.pages.get(rec.index(s));
    if(p){
      const j=clamp(Math.round(s/rec.model.meta.step)-p.span.first,0,p.span.end-p.span.first-1);
      c.fillRect(a,h-2,3,-9*p.ledger[j*19+3]!);
    }
  }
}

// A Hann-windowed pressure spectrum. Bins are peak amplitudes in Pa,
// with coherent gain accounted for. No spectrum feeds the audio graph.
const N=8192;
const cos=Float64Array.from({length:N},(_,i)=>Math.cos(2*Math.PI*i/N));
const sin=cos.map((_,i)=>-Math.sin(2*Math.PI*i/N));
const re=new Float64Array(N),im=new Float64Array(N);
export function transform(a:Float32Array) {
  im.fill(0);
  for(let i=0,j=0;i<N;i++){
    re[j]=a[i]!*(.5-.5*cos[i]!);
    let b=N>>1;while(b && (j&b)){j^=b;b>>=1;}j^=b;
  }
  for(let n=2;n<=N;n*=2)for(let start=0;start<N;start+=n){
    for(let k=0;k<n/2;k++){
      const i=start+k,j=i+n/2,t=k*N/n;
      const a=cos[t]!*re[j]!-sin[t]!*im[j]!,b=sin[t]!*re[j]!+cos[t]!*im[j]!;
      re[j]=re[i]!-a;im[j]=im[i]!-b;
      re[i]=re[i]!+a;im[i]=im[i]!+b;
    }
  }
  const out=new Float32Array(N/2);
  for(let j=1;j<out.length;j++)out[j]=4*Math.hypot(re[j]!,im[j]!)/N;
  return out;
}
function spectrum(a?:Float32Array){
  const {c,w,h}=surface("spectrum");
  if(!a)return;
  const bins=transform(a),max=peak(bins),p=bins.indexOf(max);
  const x=(hz:number)=>42+(w-63)*Math.log2(hz/28)/Math.log2(17000/28);
  const y=(db:number)=>h-47-(h-111)*clamp((db+90)/110,0,1);
  c.fillStyle=muted;
  for(const db of [-80,-60,-40,-20,0,20]){
    rule(c,40,y(db),w-19,y(db),"#33414b");c.fillText(String(db),10,y(db)+3);
  }
  for(const hz of [32,64,125,250,500,1000,2000,4000,8000,16000]){
    if(w<550&&[64,250,1000,4000,16000].includes(hz))continue;
    rule(c,x(hz),58,x(hz),h-47,"#26343b");
    c.fillText(hz<1000?String(hz):hz/1000+"k",x(hz)-7,h-29);
  }
  const fill=c.createLinearGradient(0,65,0,h-46);
  fill.addColorStop(0,honey);fill.addColorStop(.35,ice);fill.addColorStop(1,"#284c57");
  c.fillStyle=fill;
  for(let i=5;i<bins.length;i++){
    const hz=i*RATE/N;if(hz>17000)break;
    const top=y(20*Math.log10(bins[i]!));
    c.fillRect(x(hz),top,Math.max(1,.8*(x(hz+RATE/N)-x(hz))),h-47-top);
  }
  if(max>0&&p*RATE/N>=28){
    const u=x(p*RATE/N),top=y(20*Math.log10(max));
    c.fillStyle=honey;c.fillText(fmt(p*RATE/N,1)+" Hz",clamp(u-14,41,w-88),top-7);
  }
  return {max,hz:p*RATE/N};
}
export function metrics(...values:[string,string][]){
  const dl=byId("metrics");
  if(dl.children.length!==values.length){
    dl.replaceChildren(...values.map(()=>{
      const el=document.createElement("div");el.append(document.createElement("dt"),document.createElement("dd"));return el;
    }));
  }
  values.forEach(([name,value],i)=>{
    const el=dl.children[i]!;
    if(el.firstChild!.textContent!==name)el.firstChild!.textContent=name;
    if(el.lastChild!.textContent!==value)el.lastChild!.textContent=value;
  });
}
let plotTime:((ratio:number,y:number)=>number)|undefined;
export function plotSample(x:number,y:number){return plotTime?.(clamp(x/byId("plot").clientWidth,0,1),y);}

function linePlot(name:string,value:string,series:ArrayLike<number>[],where?:number,signed=false){
  write("plotName",name);write("plotValue",value);
  const {c,w,h}=surface("plot"),max=Math.max(1e-12,...series.map(peak));
  const zero=signed?h/2:h-3,sy=(zero-2)/max;
  for(const y of [3,h/2,h-3])rule(c,0,y,w,y,"#344144");
  series.forEach((line,j)=>{
    c.strokeStyle=palette[j]!;c.lineWidth=1.5;c.beginPath();
    for(let i=0;i<line.length;i++){
      const x=w*i/Math.max(1,line.length-1),y=zero-sy*line[i]!;
      if(i===0)c.moveTo(x,y);else c.lineTo(x,y);
    }
    c.stroke();
  });
  if(where!==undefined&&where>=0&&where<=1)rule(c,w*where,0,w*where,h,ivory,1.3);
}

export function strokePlot(history?:Float32Array,scan?:number){
  const {c,w,h}=surface("plot");
  write("plotName","Force before let-off");
  if(!history||history.length<24){write("plotValue","Play a key");return;}
  const duration=history[history.length-12]!;
  let max=0;
  for(let k=5;k<history.length;k+=12)max=Math.max(max,history[k]!);
  write("plotValue",scan===undefined?force(max)+" peak":fmt(scan*duration*1000,2)+" ms");
  for(const y of [3,h/2,h-3])rule(c,0,y,w,y,"#344144");
  c.strokeStyle=honey;c.lineWidth=1.6;c.beginPath();
  for(let i=0;i<history.length;i+=12){
    const x=w*history[i]!/duration,y=h-3-(h-6)*history[i+5]!/(max||1);
    if(i)c.lineTo(x,y);else c.moveTo(x,y);
  }
  c.stroke();
  if(scan!==undefined)rule(c,w*scan,0,w*scan,h,ivory,1.5);
}

export function bars(name:string,value:string,arr:ArrayLike<number>,index=-1){
  write("plotName",name);write("plotValue",value);
  const {c,w,h}=surface("plot");
  const high=peak(arr)||1;
  for(let i=0;i<arr.length;i++){
    c.fillStyle=i===index?ivory:i%2===0?honey:ice;
    c.fillRect(i*w/arr.length,h,Math.max(1,w/arr.length-1),-Math.max(1,Math.sqrt(Math.abs(arr[i]!)/high)*(h-4)));
  }
}
const at=(size:number,sample:(i:number)=>Float32Array,indices:number[])=>{
  const out=indices.map(()=>new Float32Array(size));
  for(let i=0;i<size;i++){
    const a=sample(i);
    indices.forEach((j,k)=>out[k]![i]=a[j]!);
  }
  return out;
};
const mm=(n:number)=>fmt(1000*n)+" mm", force=(n:number)=>fmt(n,1)+" N";
const ms=(s:number)=>fmt(1000*s/RATE)+" ms",joules=(v:number)=>fmt(v,3)+" J";

// At one indentation there can be different loads, even on one wire.
// Hit-test in both coordinates to distinguish loading from unloading.
function feltLoop(b:Blow,s:number,count:number,load:number){
  const {c,w,h}=surface("plot");
  const a=Math.max(b.t,b.hit-1),end=Math.min(b.fullEnd,b.clear+1);
  const rows=Array.from({length:end-a},(_,i)=>b.point(a+i));
  let top=0,depth=0;
  for(const u of rows)for(let j=0;j<count;j++){
    top=Math.max(top,u[6+j]!);depth=Math.max(depth,u[12+j]!);
  }
  const x=(u:Float32Array,j:number)=>6+(w-14)*u[12+j]!/Math.max(depth,1e-12);
  const y=(u:Float32Array,j:number)=>h-6-(h-14)*u[6+j]!/Math.max(top,1e-12);
  const probe=rows[s-a];
  write("plotName","Load vs compression");
  write("plotValue",force(load));
  for(const yy of [8,h/2,h-6])rule(c,5,yy,w-6,yy,"#344144");
  for(let j=0;j<count;j++){
    c.strokeStyle=palette[j]!;c.lineWidth=1.6;c.beginPath();
    for(const u of rows)c.lineTo(x(u,j),y(u,j));
    c.stroke();
    if(probe){
      c.fillStyle=ivory;c.beginPath();c.arc(x(probe,j),y(probe,j),4,0,2*Math.PI);c.fill();
    }
  }
  plotTime=(rx,py)=>{
    let best=Infinity,t=a;
    rows.forEach((u,i)=>{
      for(let j=0;j<count;j++){
        const dist=(x(u,j)-rx*w)**2+(y(u,j)-py)**2;
        if(dist<best){best=dist;t=a+i;}
      }
    });
    return t;
  };
  metrics(["Peak per wire",force(top)],["Max compression",mm(depth)],
    ["First wire",probe?mm(probe[12]!):"—"],["Crown speed",probe?fmt(probe[1]!)+" m/s":"—"]);
}

export function panel(rec:Recital,f:Frame,p:Page,d:Display){
  plotTime=undefined;
  const {note:n,blow:b,ledger:l,sample:s}=f;
  const model=rec.model,k=n.key-21;
  const c=model.course.subarray(k*13,k*13+13);
  const v=b?.point(clamp(s,b.t,b.caught-1));
  const strike=b?.point(b.peak);
  const hot=f.energy.indexOf(peak(f.energy));
  const now=v&&b&&s>=b.t&&s<b.caught?v[6]!+v[7]!+v[8]!:0;
  const mic=rec.mic==="direct"?0:1;
  switch(d.lens){
    case "action":{
      if(b && strike){
        const a=b.t,z=b.fullEnd-1;
        plotTime=r=>Math.round(a+r*(z-a));
        if(d.probe==="felt"){
          feltLoop(b,s,c[4]!,now);break;
        }
        if(d.probe==="bridge"){
          // spring_n excludes the inertial, pad and drag terms. Do not
          // extend the power curve into the decimated free return.
          const power=Float32Array.from({length:z-a+1},(_,i)=>{
            const y=b.point(a+i);return y[4]!*y[5]!;
          });
          const q=s>=a&&s<=z?v:undefined;
          linePlot("Elastic power",q?fmt(power[s-a]!,4)+" W":"—",[power],(s-a)/(z-a),true);
          metrics(["String pull",q?fmt(q[5]!,3)+" N":"—"],["Deflection",q?fmt(1e6*q[3]!)+" µm":"—"],
            ["Bridge speed",q?fmt(1000*q[4]!)+" mm/s":"—"],["Peak magnitude",fmt(peak(power),4)+" W"]);
          break;
        }
        const struck=[6,7,8].filter(i=>strike[i]!>0).length;
        linePlot("Felt force · "+(struck<c[4]!?struck+" of ":"")+c[4]+(c[4]===1?" wire":" wires"),force(now),at(z-a+1,i=>b.point(a+i),[6,7,8].slice(0,c[4]!)),(s-a)/(z-a));
        metrics(["Peak load",force(strike[6]!+strike[7]!+strike[8]!)],["Time loaded",ms(b.load)],
          ["Impulse",fmt(b.impulse*1000,2)+" mN·s"],["Contact runs",String(b.touches.length)]);
      }else{
        linePlot("Outside this stroke","",[]);
        metrics(["Hammer",keyName(n.key)],["Launch",fmt(n.speed)+" m/s"]);
      }
      break;
    }
    case "hands":
    case "touch":{
      const a=n.start,z=n.leave;
      const loaded=f.contacting.get(n.digit);
      const q=loaded?.note===n?loaded.u:undefined;
      const free=d.finger!==undefined&&d.pin===undefined&&!q;
      const stroke=free?undefined:f.press;
      if(stroke)plotTime=r=>Math.round(a+r*(z-a));
      const trace=stroke?at(256,i=>stroke.point(a+i*(z-a)/255),d.layer==="tendons"?[8,9]:[4]):[];
      const press=f.key.get(n.key);
      const u=press?.note===n?press.u:undefined;
      linePlot(free?"Finger lifted":d.layer==="tendons"?"Flexor · extensor":"Finger force",force(q?.[4]??0),trace,(s-a)/(z-a));
      if(d.lens==="touch"&&d.zoom){
        const area=q&&padBearing(n.key,q)?q[7]!:0;
        metrics(["Contact area",fmt(area*1e6,1)+" mm²"],["Mean pressure",q&&area?fmt(q[4]!/area/1000,1)+" kPa":"—"],
          ["Skin compression",mm(q?.[5]??0)],["Pulp compression",mm(q?.[6]??0)]);
      }else if(d.layer==="tendons")metrics(["Flexor",force(q?.[8]??0)],["Extensor",force(q?.[9]??0)],["Pad compression",mm((q?.[5]??0)+(q?.[6]??0))],["Ligament",fmt(q?.[10]??0,3)+" N·m"]);
      else metrics(["Player",handName(n.digit)],["Key travel",mm(u?.[2]??0)],["Skin",mm(q?.[5]??0)],["Pulp",mm(q?.[6]??0)]);
      break;
    }
    case "pedal":{
      const a=Math.max(0,s-RATE),z=Math.min(rec.end-1,s+RATE);
      const q=f.foot;
      const series=at(320,i=>{const at=a+i*(z-a)/319;return (rec.pages.get(rec.index(at))??p).pedalAt(at);},[0,2]);
      linePlot("Foot · pedal travel",fmt(l[3]!*100,0)+"% lift",series,(s-a)/(z-a));
      metrics(["Pedal dip",mm(q[2]!)],["Pad force",force(q[4]!)],["Achilles",force(q[8]!)],["Tibialis",force(q[9]!)],
        ...f.left?[["Soft pedal",mm(f.left[2]!)],["Shift as drawn",mm(slide(f))],["Left pad",force(f.left[4]!)]] as [string,string][]:[]);
      break;
    }
    case "strings":{
      const shape=f.wire.get(n.key);
      linePlot(shape?"First wire · transverse":"Outside top twelve",shape?mm(peak(shape.y)):"",shape?[shape.y]:[],undefined,true);
      metrics(["Speaking length",mm(c[5]!)],["Tension",force(c[7]!)],["Course",c[4]+" × "+keyName(n.key)],["Energy",fmt(f.energy[k]!*1000,2)+" mJ"]);
      break;
    }
    case "board":{
      const mode=d.mode===-1?f.vrms.indexOf(peak(f.vrms)):d.mode;
      bars("Modal speed · RMS","#"+(mode+1),f.vrms,mode);
      metrics(["Frequency",fmt(model.modes[2*mode]!,1)+" Hz"],["Damping",fmt(model.modes[2*mode+1]!*100)+"%"],
        ["Nodes",String(model.nodes.length/2||"…")],["Triangles",String(model.triangles.length/3||"…")]);
      break;
    }
    case "power":{
      bars("String energy by key",f.energy[hot]?keyName(21+hot):"At rest",f.energy,k);
      metrics(["Hammer input",joules(l[4]!)],["Stored",joules(l[5]!)],["Dissipated",joules(l[6]!)],["Residual",l[7]!.toExponential(1)+" J"]);
      break;
    }
    case "room":
    case "spectrum":{
      const a=rec.pressure(s-500,1000),b=rec.pressure(s-500,1000,mic);
      linePlot(mic?"Left · right pressure":"Direct pressure",a?fmt(a[500]!,3)+" Pa":"Loading",a&&b?mic?[a,b]:[a]:[],.5,true);
      const rms=(a?:Float32Array)=>a?fmt(Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length),3)+" Pa":"…";
      const sp=d.lens==="spectrum"?spectrum(rec.pressure(s-N/2,N,mic)):undefined;
      metrics([mic?"Left RMS":"RMS",rms(a)],[mic?"Right RMS":"Peak",mic?rms(b):a?fmt(peak(a),3)+" Pa":"…"],
        ...(sp?[[ "Peak bin",fmt(sp.hz,1)+" Hz"],["Amplitude",fmt(sp.max,4)+" Pa"]] as [string,string][]:
        [["Window",ms(1000)],["Full scale",FULL_SCALE+" Pa"]] as [string,string][]));
      break;
    }
    case "grand":{
      bars("Energy across 88 keys",l[0]+" sounding",f.energy,k);
      metrics([(s<n.launch?"Next launch · ":"At launch · ")+keyName(n.key),fmt(n.speed)+" m/s"],["Peak key force",force(n.peak)],["Strike energy",fmt(n.kinetic*1000,1)+" mJ"],["Damper lift",fmt(l[3]!*100,0)+"%"]);
      break;
    }
  }
  byId("plot").toggleAttribute("data-active",!!plotTime||d.lens==="board");
}

export function overlay(stage:Stage,d:Display,f:Frame,mic:Recital["mic"]){
  const {near,v,tendonPoints,actionPoints,hammerTip}=stage.landmarks;
  const {c,w,h}=surface("overlay");
  if(!w||!h)return;
  const key=stage.keys[(d.pin??f.note.key)-21]!;
  const labels:{a:number;b:number;width:number}[]=[];
  // The hands' joints and pads are read in the frame of the keys.
  const shift=d.lens==="touch"||d.lens==="hands"||d.lens==="live"?slide(f):0;
  function mark(p:ReturnType<typeof near>,name:string,dx:number,dy:number,col=ice){
    const {x,y,z}=stage.project(shift?p.clone().setX(p.x+shift):p);
    if(z< -1||z>1||x<0||x>w||y<0||y>h)return;
    c.font="12px -apple-system,sans-serif";
    const width=c.measureText(name).width+16;
    const a=clamp(x+dx,7,w-width-7);
    const b=[0,-30,30,-60,60].map(offset=>clamp(y+dy+offset,65,h-44)).find(b=>
      labels.every(p=>Math.abs(b-p.b)>27||a>p.a+p.width+4||p.a>a+width+4));
    if(b===undefined)return;
    labels.push({a,b,width});
    rule(c,x,y,a+width/2,b,col);
    c.fillStyle=col;c.beginPath();c.arc(x,y,3,0,2*Math.PI);c.fill();
    c.fillStyle="#090f15eb";c.beginPath();c.roundRect(a,b-12,width,24,5);c.fill();
    c.fillStyle=col;c.fillText(name,a+8,b+4);
  }
  if(d.lens==="live"&&d.inspect==="touch"){
    if(!f.contacting.size)return;
    d={...d,lens:"touch"};
  }
  if(d.lens==="action"){
    const p=actionPoints(f,key);
    if(d.jack){
      mark(p.jack,"Jack",-105,62,honey);
      mark(p.check,"Backcheck",9,64);
      if(w>440)mark(p.heel,"Wippen",-19,89);
      mark(p.pivot,"Pivot",-55,-55);
    }else{
      mark(hammerTip(f,key),"Felt · "+keyName(key.key),-62,-64,honey);
      if(!d.zoom){
        mark(p.pivot,"Pivot",-88,67);
        if(w>450)mark(v(key.x+slide(f),-.02,-.246),"Balance pin",-90,62);
      }
    }
  }else if(d.lens==="pedal"&&d.labels!==false){
    const foot=stage.foot();
    if(!foot)return;
    if(d.layer==="tendons"){
      mark(foot.achilles,"Achilles · "+force(f.foot[8]!),-116,-77,"#ffa08b");
      mark(foot.tibialis,"Tibialis anterior",41,-64);
      mark(foot.ball,"Pad · "+force(f.foot[4]!),-37,65,honey);
    }else if(d.layer==="bones"){
      mark(foot.heel,"Calcaneus",-97,56);
      mark(foot.ankle,"Ankle",22,-57);
      mark(foot.hallux,"Big toe",32,-69,honey);
    }else{
      mark(foot.heel,"Heel",-83,52);
      mark(foot.ball,"Load · "+force(f.foot[4]!),-20,71,honey);
      if(f.left&&foot.left&&f.left[4]!>0)mark(foot.left,"Soft pedal · "+force(f.left[4]!),-40,-58,honey);
    }
  }else if((d.lens==="touch"||d.lens==="hands")&&d.labels!==false){
    const n=f.note,chain=stage.digit(n.digit);
    if(!chain)return;
    const dir=n.digit<0?1:-1;
    const thumb=Math.abs(n.digit)===1;
    if(d.lens==="touch"&&d.layer==="bones"){
      mark(chain.origin,thumb?"Thumb saddle":"Knuckle",dir*75-36,-43);
      mark(chain.pip,thumb?"MCP":"PIP",dir*73-15,-29);
      mark(chain.dip,thumb?"IP":"DIP",dir*84-18,32);
    }else if(d.lens==="touch"&&d.layer==="tendons"){
      const points=tendonPoints(chain);
      if(points){
        mark(points.extensor,"Extensor",dir*93-27,-52);
        mark(points.flexor,"Flexor",dir*97-26,27,"#ffa08b");
      }
    }
    const loaded=f.contacting.get(n.digit);
    const patch=loaded&&loaded.note===n&&padBearing(n.key,loaded.u);
    if(patch){
      // Anchor the load at the rim of the solved patch at either scale.
      const along=v(0,-chain.normal.z,chain.normal.y);
      const close=d.lens==="touch"&&d.zoom;
      if(close){
        c.beginPath();
        for(let i=0;i<=48;i++){
          const t=i*Math.PI/24;
          const p=chain.contact.clone().addScaledVector(along,patch.length*Math.cos(t));
          p.x+=patch.width*Math.sin(t)+shift;
          const a=stage.project(p);
          if(a.z< -1||a.z>1)return;
          if(i)c.lineTo(a.x,a.y);else c.moveTo(a.x,a.y);
        }
        c.closePath();c.fillStyle="#e4973647";c.fill();
        c.lineWidth=3;c.strokeStyle="#492804c2";c.stroke();
        c.lineWidth=1.5;c.strokeStyle=ivory;c.stroke();
      }
      const anchor=chain.contact.clone().addScaledVector(along,patch.length);
      mark(anchor,keyName(n.key)+" · "+force(chain.probe.force),dir*79-35,close?44:54,honey);
    }else if(d.finger!==undefined)mark(chain.tip,handName(n.digit),dir*79-35,56,honey);
  }else if(d.lens==="strings"){
    mark(key.crown,"Strike · "+keyName(key.key),-56,-67,honey);
    mark(key.end,"Bridge",12,69);
  }else if(d.lens==="room"){
    const sites={hall:[3.1,.45,1.35],bench:[.65,-.88,.45],row:[4.9,.855,.58],direct:[.675,1,1]} as const;
    for(const k of Object.keys(sites) as (keyof typeof sites)[]){
      const [x,y,z]=sites[k];
      mark(near(x,y,z),{hall:"Microphones",bench:"Bench",row:"Audience",direct:"Direct"}[k],-29,k==="bench"?35:-52,k===mic?honey:ice);
    }
  }
}
