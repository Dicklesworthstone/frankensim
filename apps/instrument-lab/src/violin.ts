import {start, type Meta, type Field} from "./violinStage";

type Asset={url:string;sha:string};
declare const __VIOLIN__: {field:Asset;blocks:Asset[];audio:string}[];
type Take=Field & {player:HTMLAudioElement};
const el=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const setup=el<HTMLSelectElement>("setup"), jump=el<HTMLSelectElement>("jump");
const scrub=el<HTMLInputElement>("time"), play=el<HTMLButtonElement>("play");
const canvas=el<HTMLCanvasElement>("model"), status=el("status"),save=el<HTMLAnchorElement>("save");
const seek=el<HTMLCanvasElement>("envelope"), trace=el<HTMLCanvasElement>("trace");
const buttons=Array.from(document.querySelectorAll<HTMLButtonElement>("#views button"));
const mode=el<HTMLSelectElement>("mode");
const catalog=__VIOLIN__;
const takes:Take[]=[];
const views=[
  ["Guarneri del Gesù  ·  1743","Il Cannone","Follow the bow as it rolls across the strings. Each meter shows the force the hair applies to one string.","Bow force · N"],
  ["Hair and rosin","Stick & slip","Mint dots mark loaded contacts, gold marks the stops. Pause to step through the brief releases in the trace.","Rosin rise · °C"],
  ["12 lowest modes","The soundboard","Isolate a mode to see its contribution to surface velocity. The audio keeps all 142 modes. Rotate the violin to see the back.","Bridge power · mW"],
  ["Beneath the spruce","Bar & post","The bass bar runs under the low strings. The short post couples the plates. Mint arrows show power entering the bridge, amber arrows show power returning to the strings.","Bridge power · mW"],
];
const chapters:[number,string][]=[[1,"Opening"],[85,"Runs"],[89,"Arpeggio I"],[133,"D major"],
  [201,"Arpeggio II"],[209,"D minor"],[249,"Reprise"],[257,"Cadence"]];
let take:Take, stage:Awaited<ReturnType<typeof start>>|undefined, view=0, raf=0, frame=-1;
const lines=Array.from("GDAE",key=>{
  const line=document.createElement("div");line.className="string";
  const label=document.createElement("b");label.textContent=key;
  const rail=document.createElement("div");rail.className="rail";
  const fill=document.createElement("div");rail.append(fill);
  const number=document.createElement("output");
  line.append(label,rail,number);el("strings").append(line);
  return {fill,number};
});
const time=(t:number)=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");

async function bytes(asset:Asset){
  const inline=document.getElementById(asset.sha);
  let data:ArrayBuffer;
  if(inline){
    const raw=atob(inline.textContent!);
    const buffer=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)buffer[i]=raw.charCodeAt(i);
    data=buffer.buffer;
    inline.textContent="";
  }else{
    const response=await fetch(asset.url);
    if(!response.ok)throw Error("Missing performance data");
    data=await response.arrayBuffer();
  }
  const hash=await crypto.subtle.digest("SHA-256",data);
  const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,"0")).join("");
  if(hex!==asset.sha)throw Error("Performance checksum mismatch");
  return data;
}

async function load(i:number){
  const spec=catalog[i]!, data=await bytes(spec.field), offset=8+new DataView(data).getUint32(4,true);
  const m:Meta=JSON.parse(new TextDecoder().decode(new Uint8Array(data,8,offset-8)));
  if(m.audio!==spec.audio)throw Error("These probes belong to another take");
  const n=Math.ceil(m.samples/960);
  const shape=new Float32Array(data,offset,12*m.vertices);
  const frames=new Float32Array(data,offset+shape.byteLength,n*30);
  const slip=new Int8Array(data,offset+shape.byteLength+frames.byteLength);
  if(slip.length!==96*n || !frames.every(Number.isFinite))throw Error("Invalid probe clock");
  if(!i){
    stage=await start(canvas,m,el("renderer")).catch(e=>{
      console.error(e);el("renderer").textContent="3D unavailable · audio and probes active";return undefined;
    });
    stage?.show({shape,frames,slip,meta:m},frames.subarray(0,30),view);
  }
  const chunks:Blob[]=[];
  for(const block of spec.blocks){
    if(!i) status.textContent="Loading lossless audio  ·  "+(chunks.length+1)+" / "+spec.blocks.length;
    chunks.push(new Blob([await bytes(block)]));
  }
  const player=new Audio(URL.createObjectURL(new Blob(chunks,{type:"audio/flac"})));
  await new Promise<void>((resolve,reject)=>{
    player.onloadedmetadata=()=>Math.abs(player.duration-m.samples/m.rate)<.002?resolve():reject(Error("Wrong audio duration"));
    player.onerror=()=>reject(Error("FLAC playback unavailable"));
  });
  player.onplay=player.onpause=player.onended=()=>{if(player===take?.player){symbol();paint(true)}};
  player.onseeked=()=>{if(player===take?.player)paint(true)};
  takes[i]={meta:m,shape,frames,slip,player};
}

function symbol(){
  const paused=take.player.paused;
  play.setAttribute("aria-label",paused?"Play":"Pause");
  el("glyph").setAttribute("d",paused?"M7 4v20l17-10z":"M6 4h6v20H6zM16 4h6v20h-6z");
}
function plot(){
  const g=seek.getContext("2d")!,{width:w,height:h}=seek;
  const {frames}=take;
  g.clearRect(0,0,w,h);
  g.fillStyle="#7fb5ae";
  for(let k=0;k<w;k+=4){
    let load=0;
    const end=Math.ceil((k+4)*frames.length/(30*w));
    for(let j=Math.floor(k*frames.length/(30*w));j<end;j++){
      const at=30*j+6;
      load=Math.max(load,frames[at]!+frames[at+1]!+frames[at+2]!+frames[at+3]!);
    }
    const size=Math.max(2,h*Math.tanh(load/1.8));
    g.fillRect(k,(h-size)/2,3,size);
  }
}
function showSlip(i:number){
  const g=trace.getContext("2d")!,w=trace.width,h=trace.height;
  g.clearRect(0,0,w,h);g.fillStyle="#506464";g.fillRect(0,h/2,w,1);
  g.beginPath();let peak=0;
  for(let j=0;j<96;j++){
    const x=take.slip[96*i+j]!/127;
    const v=x*Math.abs(x)*take.meta.slipPeak;
    peak=Math.max(peak,Math.abs(v));
    g.lineTo(j*w/95,h/2-.47*h*Math.tanh(v/4));
  }
  g.strokeStyle="#ffc37e";g.lineWidth=2.6;g.stroke();
  el("peak").textContent=peak.toFixed(2)+" peak";
}
function paint(force=false){
  if(!take)return;
  const t=take.player.currentTime,i=Math.min(Math.floor(t*100+1e-6),take.frames.length/30-1);
  if(force || i!==frame){
    frame=i;
    const row=take.frames.subarray(i*30,i*30+30);
    stage?.show(take,row,view,Number(mode.value));
    const next=take.meta.bars.findIndex(n=>n>1000*t);
    const bar=next<0?take.meta.bars.length-1:next;
    el("bar").textContent="Bar "+bar;el("now").textContent=time(t);
    scrub.value=String(t);el("cursor").style.left=(100*t/take.player.duration)+"%";
    scrub.setAttribute("aria-valuetext",time(t)+", bar "+bar);
    lines.forEach(({fill,number},k)=>{
      const value=view===0?row[6+k]!:view===1?row[14+k]!:1000*row[10+k]!;
      number.textContent=value.toFixed(view===1?1:2);
      fill.style.background=value<0?"var(--amber)":"var(--cool)";
      fill.style.transform="scaleX("+Math.tanh(Math.abs(value)/(view===0?1.2:view===1?30:4))+")";
    });
    if(view===1)showSlip(i);
  }
  if(!take.player.paused && !raf && !document.hidden)raf=requestAnimationFrame(()=>{raf=0;paint()});
}
function chooseView(i:number){
  view=i;buttons.forEach((b,k)=>b.setAttribute("aria-pressed",String(i===k)));
  ["label","title","description","measure"].forEach((id,j)=>el(id).textContent=views[i]![j]!);
  el("sliding").hidden=i!==1;el("scale").hidden=i!==2;paint(true);
}
function seekTo(t:number){
  if(!take)return;
  take.player.currentTime=Math.min(Math.max(0,t),take.player.duration);paint(true);
}
function failed(e:unknown){status.textContent=String(e);console.error(e)}
function playTake(){take.player.play().catch(failed)}
function select(i:number){
  const t=take?.player.currentTime??0, playing=take && !take.player.paused;
  take?.player.pause();
  take=takes[i]!;seekTo(t);plot();symbol();
  save.href=take.player.src;save.download=i?"Chaconne-steel.flac":"Chaconne-Dominant.flac";save.hidden=false;
  if(playing)playTake();
}
async function main(){
  const info=el<HTMLDialogElement>("info");
  el("about").onclick=()=>info.showModal();el("close").onclick=()=>info.close();
  await load(0);select(0);
  const {meta,player}=take;
  meta.hz.forEach((hz,i)=>mode.add(new Option("Mode "+(i+1)+" · "+hz.toFixed(1)+" Hz",String(i))));
  mode.onchange=()=>paint(true);
  el("end").textContent=" / "+time(player.duration);
  scrub.max=String(player.duration);scrub.disabled=play.disabled=false;
  scrub.oninput=()=>seekTo(Number(scrub.value));
  jump.add(new Option("Passages",""));
  for(const [b,name] of chapters){
    if(b>=meta.bars.length)continue;
    const t=meta.bars[b-1]!/1000;
    jump.add(new Option(b+" · "+name,String(t)));
    if([1,89,133,209].includes(b)){
      const btn=document.createElement("button");btn.style.left=100*t/player.duration+"%";
      btn.textContent=name;btn.onclick=()=>seekTo(t);el("chapters").append(btn);
    }
  }
  jump.onchange=()=>{if(jump.value)seekTo(Number(jump.value));jump.selectedIndex=0};
  buttons.forEach((b,i)=>b.onclick=()=>chooseView(i));
  el("home").onclick=()=>stage?.reset();
  for(const [id,d] of [["prev",-1],["next",1]] as const){
    el(id).onclick=()=>{take.player.pause();seekTo((frame+d)/100)};
  }
  play.onclick=()=>take.player.paused?playTake():take.player.pause();
  document.addEventListener("visibilitychange",()=>paint(true));
  document.addEventListener("keydown",e=>{
    if(e.code==="Space" && e.target===document.body && !info.open){e.preventDefault();play.click()}
  });
  status.textContent=catalog.length===1?"Single take · 96 kHz":"96 kHz · Loading alternate E string…";
  if(catalog.length===2){
    await load(1);setup.disabled=false;
    setup.onchange=()=>select(setup.selectedIndex);
    status.textContent="96 kHz · Two continuous solves · Timeline shows bow force";
  }
}
main().catch(failed);
