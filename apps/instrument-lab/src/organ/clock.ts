import {bankOf,pitch,stops,watt,type Lens,type Moment} from "./controls";
import type {Episode} from "./take";

// The attack clock is independent of the transport. It never changes the
// audio playback rate or transposes an excerpt.
const el=(name:string)=>document.getElementById(name)!;
const trace=el("strip") as HTMLCanvasElement;
const top=el("sampletime") as HTMLInputElement;
const rate=el("rate") as HTMLSelectElement;
const play=el("slow");
const repeat=el("repeatAttack");
let repeating=false;
repeat.onclick=()=>{
  // A running loop can be several lengths past its first pass. Resume
  // from the displayed sample when the visitor turns off repetition.
  if(moving&&active){epoch=performance.now();base=active.frame;}
  repeating=!repeating;
  repeat.setAttribute("aria-pressed",String(repeating));
};
export const samples=el("sample") as HTMLSelectElement;
const ctx=trace.getContext("2d")!;
let active:Moment|undefined;
let moving=false,epoch=0,base=0,prev=-1;
export const inMotion=()=>moving;
let previousLayer=-1;

export const lessons:Record<Lens,[string,string,string]>={
  wind:["What happens when another voice enters?","Each ribbon links a key to a pipe. Width follows the air drawn through its slit. Find the largest rise over 50 ms while another part holds a key, then step back 10 ms at a time. Each foot has an independent pressure supply.","Find the biggest draw"],
  spectrum:["What makes the high line sparkle?","Each vertical grid line doubles the frequency. Compare 8′ and 2′ at the same note. Brighter marks below trace the stronger peaks over three seconds. Tap a row to go back.","Isolate 2′"],
  organ:["What gives the two hands different colours?","Both hands draw 8′ and 2′ stops. A little pipe called the Larigot adds a fifth above the right hand’s 2′. Listen for it when the right hand enters at 0:06.","Take out the Larigot and 4′"],
  keys:["Who plays the bass?","The upper row follows the right hand, the lower row the left. The feet play a third melody. Tap a stop knob to isolate its row of pipes, then tap again for all seven.","Isolate the pedal"],
  jet:["How does wind turn into a note?","The sheet swings across a sharp lip. Blue sites feed more air into the bore, gold sites less. The dots span one local jet half-width on either side. Scrub to watch the split reverse.","Find a crossing"],
  bore:["Why does the smaller pipe sing higher?","A wave returns sooner down a short tube. These pipes share one key. Gold shows compression, blue shows rarefaction. White arrows show the direction of air motion.","See a stopped pipe"],
  work:["Can the pipe push back?","The dial shows the last 2 ms of exchanged power. At twelve o’clock is now. Gold sends energy into the bore, blue returns it. Length uses the largest magnitude in this window.","Find a reversal"],
  air:["Where does the sound leave?","Two openings radiate on a manual pipe. A capped pedal pipe has only the mouth. The colour shows a direct pressure estimate in a vertical slice of air.","Compare the pedal"]
};
export function stopMotion(){
  moving=false;play.textContent="Slow motion";
}
export function closeStudy(){
  stopMotion();active=undefined;prev=-1;
}
export function shift(to:number){
  if(!active)return;
  stopMotion();
  const ep=active.episode;
  active.frame=Math.max(ep.a,Math.min(ep.b-1,Math.round(to)));
}
function restart(){
  if(!active)return;
  if(active.frame===active.episode.b-1)active.frame=active.episode.a;
  epoch=performance.now();base=active.frame;moving=true;
  play.textContent="Pause motion";
}
play.onclick=()=>moving?stopMotion():restart();
rate.onchange=()=>{if(moving)restart();};
top.oninput=()=>shift(+top.value);
// Several inputs can arrive before the next paint updates the slider.
el("prev").onclick=()=>{if(active)shift(active.frame-1);};
el("after").onclick=()=>{if(active)shift(active.frame+1);};
trace.onclick=e=>{
  if(!active)return;
  const r=trace.getBoundingClientRect(),{a,b}=active.episode;
  shift(a+(b-a)*(e.clientX-r.left)/r.width);
};

export function reversal(){
  if(!active)return;
  const {episode:ep,frame,lens}=active;
  const delta=(f:number)=>lens==="jet"?ep.at(f,70)-ep.take.bank[ep.key]![0][5]:-ep.at(f,8);
  for(let j=1;j<ep.b-ep.a;j++){
    const f=ep.a+(frame-ep.a+j)%(ep.b-ep.a);
    if(f>ep.a&&ep.at(f,1)>1&&delta(f)*delta(f-1)<0){shift(f);return;}
  }
}
const rises=el("rises") as HTMLCanvasElement;
let jetStarts=false;
for(const id of ["jetStarts","boreStarts"]){
  el(id).onclick=()=>{
    jetStarts=id==="jetStarts";
    if(active?.companion)compareAttack(active.episode,active.companion);
  };
}
new ResizeObserver(()=>{
  if(active?.companion&&rises.clientWidth&&rises.width!==2*rises.clientWidth)
    compareAttack(active.episode,active.companion);
}).observe(rises);
function compareAttack(ep:Episode,other:Episode){
  const {a,b}=ep;
  el("jetStarts").setAttribute("aria-pressed",String(jetStarts));
  el("boreStarts").setAttribute("aria-pressed",String(!jetStarts));
  const quantity=jetStarts?"Jet flow · L/s":"Mid-bore · 10 ms RMS · Pa";
  el("quantity").textContent=quantity;
  rises.setAttribute("aria-label",quantity+" for both pipes. Tap to inspect a sample.");
  const e=ep.take.events[ep.key]!;
  const j=e.findIndex((t,i)=>!(i%2)&&Math.max(0,t-480)===a);
  if(j<0||other.a!==a||other.b!==b)throw Error("Attack clocks disagree");
  const on=e[j]!,lift=Math.min(b,e[j+1]!);
  // Scan the selected window without passing every sample as a call argument.
  function peak(signal:Float64Array){
    let max=-Infinity;
    for(let i=0;i<signal.length;i++)max=Math.max(max,signal[i]!);
    return max;
  }
  const curves=[ep,other].map((p,i)=>{
    const flow=new Float64Array(b-a),pressure=new Float64Array(b-a);
    let energy=0;
    for(let f=a;f<b;f++){
      energy+=p.at(f,21)**2-p.at(f-480,21)**2;
      flow[f-a]=1000*p.at(f,2);
      pressure[f-a]=Math.sqrt(Math.max(0,energy)/480);
    }
    function half(signal:Float64Array){
      const held=signal.subarray(on-a,lift-a);
      const threshold=peak(held)/2;
      return on+held.findIndex(v=>v>=threshold);
    }
    const jet=half(flow),bore=half(pressure);
    const colour=i?"#6cdcec":"#ffca70";
    const label=stops[bankOf(p.key)]!;
    return {curve:jetStarts?flow:pressure,f:jetStarts?jet:bore,jet,bore,colour,label};
  });
  const gap=(field:"jet"|"bore")=>(Math.abs(curves[0]![field]-curves[1]![field])/48).toFixed(2);
  el("startGaps").textContent="Half-flow gap "+gap("jet")+" ms · Half-pressure gap "+gap("bore")+" ms";
  const [early,late]=curves.slice().sort((x,y)=>x.f-y.f);
  const scale=Math.max(peak(curves[0]!.curve),peak(curves[1]!.curve),1e-10);
  el("response").hidden=false;
  el("delay").textContent=early!.f===late!.f?"Same sample":
    early!.label+" first by "+((late!.f-early!.f)/48).toFixed(2)+" ms";
  el("arrivals").replaceChildren(...curves.map(({label,colour,f})=>{
    const button=document.createElement("button");
    button.style.color=colour;
    button.textContent=label+"  ·  "+((f-on)/48).toFixed(2)+" ms";
    button.onclick=()=>shift(f);
    return button;
  }));
  const w=rises.width=2*rises.clientWidth,h=rises.height=176;
  const g=rises.getContext("2d")!;
  const x=(f:number)=>w*(f-a)/(b-a),y=(p:number)=>h-9-p/scale*(h-43);
  g.fillStyle="#6cdcec0f";g.fillRect(x(on),0,x(lift)-x(on),h);
  g.font="20px Jet";g.fillStyle="#acc6d1";
  g.fillText("Key down",x(on)+5,22);
  if(w>760)g.fillText("Lift",x(lift)+5,22);
  g.textAlign="right";g.fillText(jetStarts?scale.toFixed(3)+" L/s":scale.toFixed(1)+" Pa",w-10,22);
  for(const time of [on,lift])g.fillRect(x(time),0,2,h);
  for(const {curve,colour,f} of curves){
    g.beginPath();g.lineWidth=3;g.strokeStyle=colour;
    for(let i=0;i<b-a;i++)g.lineTo(x(i+a),y(curve[i]!));
    g.stroke();
    g.fillStyle=colour;g.beginPath();g.arc(x(f),y(curve[f-a]!),8,0,Math.PI*2);g.fill();
  }
  rises.onclick=ev=>shift(a+(b-a)*(ev.clientX-rises.getBoundingClientRect().left)/rises.clientWidth);
}
export function openStudy(lens:Lens,episode:Episode,companion:Episode|undefined,resumeAt?:number,layer=0){
  closeStudy();
  const {a,b}=episode;
  // Start after the pressure rise. Anchor to the first positive sign
  // change of mouth flow in the window, never to a synthetic oscillator.
  let frame=Math.min(a+3200,b-1);
  while(frame<b-1 && !(episode.at(frame,3)>0&&episode.at(frame-1,3)<=0))frame++;
  if(frame===b-1)frame=a+Math.floor((b-a)*.4);
  if(resumeAt!==undefined&&resumeAt>=a&&resumeAt<b)frame=resumeAt;
  active={episode,companion,frame,lens,layer};
  if(companion)compareAttack(episode,companion);
  top.min=String(a);top.max=String(b-1);
  samples.value=episode.key;
  const t=a/48000;
  el("when").textContent=Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0")+" · "+pitch(episode.key);
  if(episode.take.sheet&&lens==="bore"){
    let wide=a,narrow=a;
    for(let f=a+1;f<b;f++){
      if(episode.at(f,79)>episode.at(wide,79))wide=f;
      if(episode.at(f,79)<episode.at(narrow,79))narrow=f;
    }
    el("outward").onclick=()=>shift(wide);
    el("inward").onclick=()=>shift(narrow);
  }
  paintStrip();
}
export function paintStrip(){
  if(!active)return;
  const {episode,lens,layer}=active;
  const {a,b}=episode;
  const w=trace.width=600,h=trace.height=135;
  let peak=1e-10;
  const col=lens==="work"?(layer===4?11:8):lens==="bore"&&layer===3&&episode.take.sheet?79:3;
  el("traceLabel").textContent=col===11?"Turbulence · W":col===8?"Into bore · W":col===79?"Mid-wall · nm":"Mouth flow · L/s";
  trace.setAttribute("aria-label",col===11?"Turbulent power on the plug":col===8?"Power into the bore":col===79?
    "Change of radius at mid-bore during this attack":"Mouth flow around this attack");
  // The columns partition the attack. Keep their zero-inclusive extrema at
  // full precision so we can normalize after finding the shared peak.
  const bounds=new Float64Array(2*w),sign=col===8?-1:1;
  let f=a;
  for(let j=0;j<w;j++){
    const end=a+Math.floor((j+1)*(b-a)/w);
    let lo=0,hi=0;
    for(;f<end;f++){
      const v=episode.at(f,col);
      lo=Math.min(lo,v);hi=Math.max(hi,v);
    }
    peak=Math.max(peak,-lo,hi);
    bounds[2*j]=sign<0?hi:lo;
    bounds[2*j+1]=sign<0?lo:hi;
  }
  ctx.fillStyle="#081319";ctx.fillRect(0,0,w,h);
  for(let j=0;j<w;j++){
    const lo=bounds[2*j]!/peak*sign,hi=bounds[2*j+1]!/peak*sign;
    ctx.fillStyle="#ffc778";ctx.fillRect(j,h/2-hi*62,1,hi*62+1);
    ctx.fillStyle="#53bfdf";ctx.fillRect(j,h/2,1,1-lo*62);
  }
}

export function motion(){
  if(!active)return undefined;
  const ep=active.episode;
  if(moving){
    const next=base+Math.floor((performance.now()-epoch)*+rate.value*.001);
    active.frame=repeating?ep.a+(next-ep.a)%(ep.b-ep.a):Math.min(ep.b-1,next);
    if(!repeating&&active.frame===ep.b-1)stopMotion();
  }
  const frame=active.frame;
  if(prev===frame&&active.layer===previousLayer)return active;
  prev=frame;previousLayer=active.layer;top.value=String(frame);
  trace.parentElement!.style.setProperty("--point",100*(frame-ep.a)/(ep.b-ep.a)+"%");
  if(active.companion)rises.parentElement!.style.setProperty("--point",100*(frame-ep.a)/(ep.b-ep.a)+"%");
  const at=(i:number)=>ep.at(frame,i);
  el("stamp").textContent=((frame-ep.a)/48).toFixed(3)+" ms · #"+(frame-ep.a);
  const rows=active.lens==="bore"&&active.layer===3&&ep.take.sheet?[
      ["Radius",(ep.take.bank[ep.key]![0][1]*1000).toFixed(2)+" mm"],["Wall",(ep.take.bank[ep.key]![0][7]*1000).toFixed(3)+" mm"],
      ["Centre",at(21).toFixed(1)+" Pa"],["Motion",(at(79)*1e9).toFixed(3)+" nm"]]:
    active.lens==="work"?[
      ["Jet",watt(at(7))],["Into bore",watt(-at(8))],["Vortices",watt(at(9))],["Rim",watt(at(10))],["Turbulence",watt(at(11))],["Net on plug",watt(at(12))]]:
    active.lens==="jet"?[
      ["Foot",at(0).toFixed(1)+" Pa"],["At lip",at(6).toFixed(1)+" m/s"],
      ["Jet",(1000*at(2)).toFixed(2)+" L/s"],["Inward",(1000*at(5)).toFixed(2)+" L/s"]]:
      [["At mouth",at(13).toFixed(1)+" Pa"],["At top",at(29).toFixed(1)+" Pa"],
       ["Mouth",(1000*at(3)).toFixed(2)+" L/s"],["Top",(1000*at(4)).toFixed(2)+" L/s"]];
  const div=el("metrics");
  if(div.childElementCount!==rows.length)div.replaceChildren(...rows.map(()=>document.createElement("div")));
  rows.forEach(([label,v],j)=>{div.children[j]!.textContent=label+"  "+v;});
  return active;
}
